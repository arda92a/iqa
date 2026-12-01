"""Convert a downloaded dataset into the unified Jev-IQA record format.

Unified record (one JSON line per image)::

    {
      "id": "agiqa3k/AttnGAN_normal_000.jpg",   # unique, stable
      "dataset": "agiqa3k",
      "image": "raw/agiqa3k/images/.../x.jpg",   # relative to $JEVIQA_DATA_ROOT
      "prompt": "a photo of ...",
      "official_split": null | "train" | "val" | "test",
      "generator": null | "...",
      "quality": 3.42,  "quality_std": 0.61,  "quality_raw": 2.85,   # normalised to [1, K]
      "align": 4.01,    "align_std": 0.55,    "align_raw": 3.76,
      ...
    }

Labels that a dataset does not provide are stored as null and masked in the loss.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from ..utils.io import data_root, save_json, write_jsonl
from ..utils.logging import get_logger
from .files import completed_dirs, iter_images
from .registry import annotations_path, get_spec, num_bins, processed_dir, raw_dir
from .soft_labels import normalize_mos

log = get_logger(__name__)

LABEL_FIELDS = ("quality", "align", "authenticity")

FIELD_CANDIDATES: dict[str, list[str]] = {
    "image": ["name", "image", "image_name", "img_name", "img", "filename", "file_name", "file", "path",
              "image_path", "img_path", "im_loc", "image_id", "__key__"],
    "prompt": ["prompt", "prompts", "text", "caption", "text_prompt"],
    "quality": ["mos_quality", "quality", "mos_q", "quality_mos", "mosz_quality", "mos", "score", "gt_score"],
    "quality_std": ["std_quality", "quality_std", "std_q", "std"],
    "align": ["mos_align", "align", "alignment", "mos_alignment", "correspondence", "mos_correspondence",
              "consistency", "mos_consistency", "mos_c", "text_alignment"],
    "align_std": ["std_align", "align_std", "std_alignment", "std_correspondence"],
    "authenticity": ["mos_authenticity", "authenticity", "mos_a", "authenticity_mos"],
    "generator": ["model", "generator", "source", "method", "gen_model"],
}


# --------------------------------------------------------------------------- table reading
def _read_json_table(path: Path) -> pd.DataFrame | None:
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        return pd.DataFrame(obj)
    if isinstance(obj, dict):
        vals = list(obj.values())
        if vals and all(isinstance(v, dict) for v in vals):
            return pd.DataFrame.from_dict(obj, orient="index").reset_index(names="__key__")
        if vals and all(isinstance(v, list) for v in vals) and len({len(v) for v in vals}) == 1:
            return pd.DataFrame(obj)
        if vals and all(isinstance(v, (int, float)) for v in vals):  # {image: score}
            return pd.DataFrame({"__key__": list(obj), "mos": vals})
    return None


def read_table(path: Path) -> pd.DataFrame | None:
    suf = path.suffix.lower()
    try:
        if suf == ".csv":
            for enc in ("utf-8-sig", "gbk", "latin1"):
                try:
                    df = pd.read_csv(path, encoding=enc)
                    break
                except UnicodeDecodeError:
                    continue
            if df.shape[1] == 1:  # maybe another delimiter
                df = pd.read_csv(path, sep=None, engine="python", encoding=enc)
            return df
        if suf == ".tsv":
            return pd.read_csv(path, sep="\t")
        if suf in (".xlsx", ".xls"):
            return pd.read_excel(path)
        if suf == ".json":
            return _read_json_table(path)
    except Exception as e:  # noqa: BLE001
        log.debug(f"could not read {path}: {e}")
    return None


def resolve_columns(df: pd.DataFrame, overrides: dict, wanted: list[str]) -> dict[str, str]:
    """Map semantic fields -> dataframe columns. Overrides are tried first, then candidates."""
    lower = {str(c).strip().lower(): c for c in df.columns}
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for field in ["image", "prompt", *wanted, *(f"{w}_std" for w in wanted if f"{w}_std" in FIELD_CANDIDATES),
                  "generator"]:
        cands = ([overrides[field]] if field in overrides else []) + FIELD_CANDIDATES.get(field, [])
        for c in cands:
            col = lower.get(str(c).strip().lower())
            if col is not None and col not in used:
                if field in LABEL_FIELDS and not pd.api.types.is_numeric_dtype(df[col]):
                    continue
                mapping[field] = col
                used.add(col)
                break
    return mapping


# --------------------------------------------------------------------------- image index
class ImageIndex:
    def __init__(self, roots: list[Path]):
        self.by_name: dict[str, list[Path]] = defaultdict(list)
        self.by_stem: dict[str, list[Path]] = defaultdict(list)
        n = 0
        for root in roots:
            for p in iter_images(root):
                self.by_name[p.name].append(p)
                self.by_stem[p.stem].append(p)
                n += 1
        self.size = n

    @staticmethod
    def _norm_key(key) -> str:
        if isinstance(key, float) and key.is_integer():
            key = int(key)
        return str(key).strip().replace("\\", "/")

    def lookup(self, key) -> tuple[Path | None, str]:
        """Returns (path, status) with status in {ok, missing, ambiguous}."""
        key = self._norm_key(key)
        name = key.split("/")[-1]
        cands = self.by_name.get(name) or self.by_stem.get(name) or self.by_stem.get(Path(name).stem) or []
        if not cands:
            return None, "missing"
        if len(cands) == 1:
            return cands[0], "ok"
        suffix = [c for c in cands if c.as_posix().endswith(key)]
        if len(suffix) == 1:
            return suffix[0], "ok"
        return None, "ambiguous"


# --------------------------------------------------------------------------- main logic
def _search_roots(name: str) -> list[Path]:
    roots = completed_dirs(raw_dir(name))
    if not roots:
        raise FileNotFoundError(f"No completed downloads under {raw_dir(name)}. Run scripts/01_download_data.py first.")
    return roots


def _glob_tables(roots: list[Path], patterns: list[str]) -> list[Path]:
    seen, out = set(), []
    for pat in patterns:
        for r in roots:
            for p in sorted(r.glob(pat)):
                if p.is_file() and p not in seen and "__MACOSX" not in p.parts:
                    seen.add(p)
                    out.append(p)
    return out


def find_table(roots: list[Path], patterns: list[str], overrides: dict, tasks: list[str]):
    """Pick the table resolving the most fields (ties -> more rows)."""
    best = None
    for p in _glob_tables(roots, patterns):
        df = read_table(p)
        if df is None or df.empty:
            continue
        m = resolve_columns(df, overrides, tasks)
        n_labels = sum(f in m for f in tasks)
        if "image" not in m or n_labels == 0:
            continue
        score = (n_labels, "prompt" in m, len(df))
        if best is None or score > best[0]:
            best = (score, p, df, m)
    if best is None:
        raise RuntimeError(
            f"No annotation table with an image column + one of {tasks} found (patterns={patterns}).\n"
            f"Run `python scripts/inspect_dataset.py <name>` and set `columns:` in configs/data/datasets.yaml."
        )
    _, p, df, m = best
    return p, df, m


def _container(x) -> dict:
    return OmegaConf.to_container(x, resolve=True) if OmegaConf.is_config(x) else dict(x or {})


def _to_float(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def prepare_dataset(name: str, max_missing_ratio: float | None = None) -> dict:
    spec: DictConfig = get_spec(name)
    K = num_bins()
    tasks = [t for t in spec.tasks if t in LABEL_FIELDS]
    overrides = _container(spec.get("columns"))
    roots = _search_roots(name)
    index = ImageIndex(roots)
    log.info(f"[{name}] indexed {index.size} images under {len(roots)} download dir(s)")

    # 1) collect (table, split) pairs
    tables: list[tuple[str | None, Path, pd.DataFrame, dict]] = []
    if spec.get("split_tables"):
        for split, pat in spec.split_tables.items():
            p, df, m = find_table(roots, [pat], overrides, tasks) if _glob_tables(roots, [pat]) else (None,) * 3
            if p is None:
                log.warning(f"[{name}] no table for official split '{split}' ({pat})")
                continue
            tables.append((split, p, df, m))
    else:
        patterns = list(spec.get("annotation_patterns") or ["**/*.csv", "**/*.json", "**/*.xlsx"])
        p, df, m = find_table(roots, patterns, overrides, tasks)
        n0 = len(df)
        df = df.drop_duplicates(subset=[m["image"]], keep="first")  # e.g. one row per QA pair
        if len(df) < n0:
            log.info(f"[{name}] dropped {n0 - len(df)} duplicate rows (same image)")
        if spec.get("split_lists"):  # official membership lists (labels come from the main table)
            key = df[m["image"]].astype(str).map(lambda x: Path(x).name)
            df = df.assign(__split__=None)
            for split, pat in spec.split_lists.items():
                files = _glob_tables(roots, [pat])
                if not files:
                    raise FileNotFoundError(f"[{name}] split list '{split}' not found ({pat})")
                lst = read_table(files[0])
                col = resolve_columns(lst, overrides, [])["image"]
                names = set(lst[col].astype(str).map(lambda x: Path(x).name))
                df.loc[key.isin(names), "__split__"] = split
                log.info(f"[{name}] official {split}: {len(names)} listed, {int(key.isin(names).sum())} matched")
            for split, g in df.groupby("__split__", dropna=False):
                tables.append((None if pd.isna(split) else split, p, g, m))
        else:
            tables.append((None, p, df, m))

    # 2) rows -> raw records
    rows, stats = [], defaultdict(int)
    for split, p, df, m in tables:
        log.info(f"[{name}] table {p.relative_to(data_root())} split={split} rows={len(df)} columns={m}")
        tmpl = spec.get("image_template")
        for _, row in df.iterrows():
            key = row[m["image"]]
            if tmpl:
                key = tmpl.format(key)
            path, status = index.lookup(key)
            stats[status] += 1
            if path is None:
                continue
            rec = {
                "dataset": name,
                "image": path.relative_to(data_root()).as_posix(),
                "prompt": str(row[m["prompt"]]) if "prompt" in m and pd.notna(row[m["prompt"]]) else "",
                "official_split": split,
                "generator": str(row[m["generator"]]) if "generator" in m else None,
            }
            if rec["generator"] is None and spec.get("generator_regex"):
                g = re.match(spec.generator_regex, path.name)
                rec["generator"] = g.group(1) if g else None
            for t in tasks:
                rec[f"{t}_raw"] = _to_float(row[m[t]]) if t in m else None
                rec[f"{t}_std_raw"] = _to_float(row[m[f"{t}_std"]]) if f"{t}_std" in m else None
            if all(rec[f"{t}_raw"] is None for t in tasks):
                stats["unlabeled"] += 1
                continue
            rows.append(rec)

    total = stats["ok"] + stats["missing"] + stats["ambiguous"]
    miss_ratio = 1.0 - stats["ok"] / max(total, 1)
    thr = max_missing_ratio if max_missing_ratio is not None else float(spec.get("max_missing_ratio", 0.05))
    log.info(f"[{name}] image matching: {dict(stats)} (missing ratio {miss_ratio:.3f})")
    if miss_ratio > thr:
        raise RuntimeError(f"[{name}] {miss_ratio:.1%} of rows could not be matched to images (> {thr:.0%}). "
                           f"Check `image_template`/`columns.image` in the registry.")
    if "align" in tasks and not any(r["prompt"] for r in rows):
        raise RuntimeError(f"[{name}] align task requested but no prompts found. Set `columns.prompt`.")

    # 3) normalise MOS to [1, K]
    ranges = {}
    mos_range = _container(spec.get("mos_range"))
    for t in tasks:
        vals = [r[f"{t}_raw"] for r in rows if r[f"{t}_raw"] is not None]
        if not vals:
            continue
        lo, hi = mos_range.get(t, [min(vals), max(vals)])
        ranges[t] = [float(lo), float(hi)]
        scale = (K - 1) / (hi - lo)
        for r in rows:
            v, s = r[f"{t}_raw"], r.pop(f"{t}_std_raw")
            r[t] = None if v is None else round(normalize_mos(v, lo, hi, K), 5)
            r[f"{t}_std"] = None if s is None else round(s * scale, 5)
    for r in rows:  # tasks with no values at all
        for t in tasks:
            r.setdefault(t, None)
            r.setdefault(f"{t}_std", None)
            r.pop(f"{t}_std_raw", None)

    # 4) ids (unique)
    seen = defaultdict(int)
    for r in rows:
        base = f"{name}/" + "/".join(Path(r["image"]).parts[-2:])
        seen[base] += 1
        r["id"] = base if seen[base] == 1 else f"{base}#{seen[base]}"

    out = annotations_path(name)
    n = write_jsonl(out, rows)
    meta = {
        "dataset": name, "num_records": n, "tasks": tasks, "num_bins": K, "mos_ranges": ranges,
        "tables": [{"split": s, "path": str(p), "columns": m} for s, p, _, m in tables],
        "matching": dict(stats),
        "official_splits": sorted({str(r["official_split"]) for r in rows}),
    }
    save_json(meta, processed_dir(name) / "meta.json")
    log.info(f"[{name}] wrote {n} records -> {out}")
    return meta
