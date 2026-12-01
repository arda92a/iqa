"""Download datasets described in configs/data/datasets.yaml (HF Hub / URL / ModelScope / manual)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from ..utils.logging import get_logger
from .files import DONE_MARKER, count_images, extract_archives, iter_tables
from .registry import get_spec, raw_dir

log = get_logger(__name__)


def _slug(alt: DictConfig) -> str:
    key = alt.get("repo_id") or alt.get("url") or alt.get("name") or ("urls" if alt.get("urls") else "manual")
    key = key.rstrip("/").split("://")[-1]
    return f"{alt.type}__" + re.sub(r"[^A-Za-z0-9._-]+", "_", key)[-80:]


# --------------------------------------------------------------------------- fetchers
def _fetch_hf(alt: DictConfig, dest: Path) -> None:
    from huggingface_hub import snapshot_download

    allow = list(alt.allow_patterns) if alt.get("allow_patterns") else None
    log.info(f"[hf] {alt.repo_id} (allow={allow}) -> {dest}")
    snapshot_download(
        repo_id=alt.repo_id,
        repo_type=alt.get("repo_type", "dataset"),
        revision=alt.get("revision"),
        local_dir=str(dest),
        allow_patterns=allow,
        token=os.environ.get("HF_TOKEN"),
        max_workers=int(os.environ.get("JEVIQA_DL_WORKERS", 8)),
    )


def _fetch_url(alt: DictConfig, dest: Path) -> None:
    """`url` (+ optional `filename`) or `urls: [{url, filename}, ...]`."""
    items = list(alt.urls) if alt.get("urls") else [{"url": alt.url, "filename": alt.get("filename")}]
    for it in items:
        fname = it.get("filename") or it["url"].split("?")[0].rstrip("/").split("/")[-1]
        _download_file(it["url"], dest / fname)


def _download_file(url: str, out: Path, retries: int = 8) -> None:
    import requests
    from tqdm import tqdm

    fname = out.name
    if out.exists():
        return
    part = out.with_suffix(out.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            pos = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={pos}-"} if pos else {}
            with requests.get(url, stream=True, timeout=60, headers=headers) as r:
                if r.status_code == 416:  # already complete
                    break
                r.raise_for_status()
                if pos and r.status_code != 206:  # server ignored Range -> restart
                    pos = 0
                total = int(r.headers.get("content-length", 0)) + pos
                mode = "ab" if pos else "wb"
                with open(part, mode) as f, tqdm(total=total or None, initial=pos, unit="B", unit_scale=True,
                                                 desc=fname) as bar:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
            break
        except Exception as e:  # noqa: BLE001
            log.warning(f"[url] attempt {attempt}/{retries} failed: {e}")
            if attempt == retries:
                raise
            time.sleep(2 * attempt)
    part.rename(out)


def _fetch_modelscope(alt: DictConfig, dest: Path) -> None:
    exe = shutil.which("modelscope")
    if exe is None:
        raise RuntimeError("`modelscope` CLI not found. `pip install modelscope` (or `.[modelscope]`).")
    cmd = [exe, "download", "--dataset", alt.repo_id, "--local_dir", str(dest)]
    log.info("[modelscope] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def _fetch_manual(alt: DictConfig, dest: Path) -> None:
    if any(dest.iterdir()):
        return
    raise RuntimeError(f"Manual download required. Put the files into {dest}\n  {alt.get('instructions', '')}")


FETCHERS = {"hf": _fetch_hf, "url": _fetch_url, "modelscope": _fetch_modelscope, "manual": _fetch_manual}


# --------------------------------------------------------------------------- verification
def _verify(dest: Path, expect: DictConfig | None) -> dict:
    stats = {"images": count_images(dest), "tables": sum(1 for _ in iter_tables(dest))}
    if expect:
        if stats["images"] < int(expect.get("min_images", 0)):
            raise RuntimeError(f"expected >= {expect.min_images} images, found {stats['images']}")
        if stats["tables"] < int(expect.get("min_tables", 0)):
            raise RuntimeError(f"expected >= {expect.min_tables} annotation tables, found {stats['tables']}")
    return stats


# --------------------------------------------------------------------------- public API
def download_dataset(name: str, force: bool = False, remove_archives: bool = False) -> dict:
    spec = get_spec(name)
    root = raw_dir(name)
    summary = {}
    for comp, alternatives in spec.sources.items():
        errors = []
        for alt in alternatives:
            dest = root / comp / _slug(alt)
            marker = dest / DONE_MARKER
            if marker.exists() and not force:
                log.info(f"[{name}/{comp}] already done: {dest}")
                summary[comp] = json.loads(marker.read_text() or "{}")
                break
            dest.mkdir(parents=True, exist_ok=True)
            try:
                FETCHERS[alt.type](alt, dest)
                extract_archives(dest, remove=remove_archives)
                stats = _verify(dest, alt.get("expect"))
                info = {"source": OmegaConf.to_container(alt), "dir": str(dest), **stats}
                marker.write_text(json.dumps(info, indent=2))
                summary[comp] = info
                log.info(f"[{name}/{comp}] OK via {alt.type}: {stats}")
                break
            except Exception as e:  # noqa: BLE001
                log.warning(f"[{name}/{comp}] alternative {_slug(alt)} failed: {e}")
                errors.append(f"{_slug(alt)}: {e}")
        else:
            raise RuntimeError(
                f"[{name}/{comp}] all alternatives failed:\n  " + "\n  ".join(errors)
                + f"\nDownload manually into {root / comp / 'manual__files'} and create an empty "
                f"'{DONE_MARKER}' file there, then re-run prepare."
            )
    return summary
