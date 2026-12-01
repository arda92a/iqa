"""File-system helpers shared by download/prepare: archive extraction, image/table discovery."""
from __future__ import annotations

import os
import shutil
import tarfile
import zipfile
from pathlib import Path

from ..utils.logging import get_logger

log = get_logger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
TABLE_EXTS = {".csv", ".tsv", ".xlsx", ".xls", ".json"}
DONE_MARKER = ".jeviqa_done"


def _is_junk(p: Path) -> bool:
    return "__MACOSX" in p.parts or p.name.startswith("._") or any(part.startswith(".cache") for part in p.parts)


def iter_images(root: Path):
    for p in root.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS and p.is_file() and not _is_junk(p):
            yield p


def iter_tables(root: Path):
    for p in root.rglob("*"):
        if p.suffix.lower() in TABLE_EXTS and p.is_file() and not _is_junk(p):
            yield p


def count_images(root: Path) -> int:
    return sum(1 for _ in iter_images(root))


def _is_archive(p: Path) -> bool:
    n = p.name.lower()
    return n.endswith((".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz"))


def _archive_stem(p: Path) -> str:
    n = p.name
    for suf in (".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".zip", ".tar"):
        if n.lower().endswith(suf):
            return n[: -len(suf)]
    return p.stem


def _within(base: Path, target: Path) -> bool:
    base, target = base.resolve(), target.resolve()
    return target == base or str(target).startswith(str(base) + os.sep)


def _extract_zip(path: Path, out: Path) -> None:
    with zipfile.ZipFile(path) as zf:
        for m in zf.infolist():
            if not _within(out, out / m.filename):
                raise RuntimeError(f"Unsafe path in zip {path}: {m.filename}")
        zf.extractall(out)


def _extract_tar(path: Path, out: Path) -> None:
    with tarfile.open(path) as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(out, filter="data")
        else:
            for m in tf.getmembers():
                if not _within(out, out / m.name) or m.issym() or m.islnk():
                    raise RuntimeError(f"Unsafe member in tar {path}: {m.name}")
            tf.extractall(out)


def _join_split_zips(root: Path) -> None:
    """Concatenate `x.zip.001, x.zip.002, ...` into `x.zip` (simple byte-split archives)."""
    groups: dict[Path, list[Path]] = {}
    for p in root.rglob("*.zip.[0-9][0-9][0-9]"):
        groups.setdefault(p.with_name(p.name.rsplit(".", 1)[0]), []).append(p)
    for target, parts in groups.items():
        if target.exists():
            continue
        log.info(f"Joining {len(parts)} parts -> {target.name}")
        with open(target, "wb") as w:
            for part in sorted(parts):
                with open(part, "rb") as r:
                    shutil.copyfileobj(r, w, 1 << 24)


def extract_archives(root: Path, remove: bool = False, max_depth: int = 3) -> int:
    """Extract every archive below `root` next to itself (into <stem>/). Idempotent via markers."""
    _join_split_zips(root)
    n = 0
    for _ in range(max_depth):
        new = 0
        for p in sorted(root.rglob("*")):
            if not p.is_file() or not _is_archive(p) or _is_junk(p):
                continue
            marker = p.with_name(p.name + ".extracted")
            if marker.exists():
                continue
            out = p.parent / _archive_stem(p)
            out.mkdir(parents=True, exist_ok=True)
            log.info(f"Extracting {p.relative_to(root)} -> {out.relative_to(root)}/")
            if p.name.lower().endswith(".zip"):
                _extract_zip(p, out)
            else:
                _extract_tar(p, out)
            marker.touch()
            if remove:
                p.unlink()
            new += 1
        n += new
        if new == 0:
            break
    return n


def completed_dirs(raw_root: Path) -> list[Path]:
    """All component/alternative dirs below raw/<dataset> that finished downloading."""
    return sorted(m.parent for m in raw_root.rglob(DONE_MARKER))
