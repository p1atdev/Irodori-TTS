"""Portable, atomic manifests and an explicitly configurable SSD cache."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path


def cache_root(value: str | Path | None = None) -> Path:
    return (
        Path(value or os.environ.get("IRODORI_PALETTE_CACHE", "~/.cache/irodori-palette"))
        .expanduser()
        .resolve()
    )


def configure_cache(value: str | Path | None = None) -> Path:
    root = cache_root(value)
    root.mkdir(parents=True, exist_ok=True)
    # Keep HF_HOME/token untouched so the user's existing login remains usable.
    os.environ["HF_HUB_CACHE"] = str(root / "hub")
    os.environ["HF_XET_CACHE"] = str(root / "xet")
    os.environ["TORCH_HOME"] = str(root / "torch")
    # Variable sequence lengths otherwise repeatedly build cuDNN attention plans.
    os.environ.setdefault("IRODORI_SDPA_CUDNN", "0")
    temporary = root / "tmp"
    temporary.mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(temporary)
    import tempfile

    tempfile.tempdir = str(temporary)
    return root


def require_space(path: Path, extra_bytes: int = 0, reserve_gib: float = 8) -> int:
    probe = path.resolve()
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    required = extra_bytes + int(reserve_gib * 1024**3)
    if free < required:
        raise OSError(
            f"Insufficient space on {probe}: {free / 1024**3:.2f} GiB free; "
            f"need {extra_bytes / 1024**3:.2f} GiB plus {reserve_gib:g} GiB reserve."
        )
    return free


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    temporary.replace(path)


def read_jsonl(path: str | Path) -> list[dict]:
    # JSON strings may contain Unicode line separators (e.g. U+2028).
    # str.splitlines() splits those inside records; JSONL uses physical newlines.
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def fingerprint(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_relative(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes dataset/cache root: {relative}")
    return path
