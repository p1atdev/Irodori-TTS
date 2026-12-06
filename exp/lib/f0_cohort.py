"""Fast parallel F0 estimation and pitch-band stratified character selection."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .io import DEFAULT_DATASET_ROOT, read_jsonl

F0_BANDS = (
    ("low_male", 0.0, 175.0),
    ("mid_low", 175.0, 235.0),
    ("mid_high", 235.0, 295.0),
    ("high_female", 295.0, 1000.0),
)


def _estimate_char_f0(args: tuple[str, list[str], str]) -> tuple[str, float]:
    char, rel_paths, dataset_root = args
    root = Path(dataset_root)
    f0_vals = []
    for rel in rel_paths:
        wav, sr = sf.read(str(root / rel), dtype="float32", always_2d=True)
        mono = wav.mean(axis=1)
        if sr != 16000:
            mono = librosa.resample(mono, orig_sr=sr, target_sr=16000)
            sr = 16000
        # Limit to first 5s for speed
        mono = mono[: sr * 5]
        f0 = librosa.yin(mono, fmin=60.0, fmax=580.0, sr=sr)
        voiced = f0[np.isfinite(f0) & (f0 > 65.0) & (f0 < 560.0)]
        if len(voiced) >= 5:
            f0_vals.append(float(np.median(voiced)))
    return char, float(np.median(f0_vals)) if f0_vals else float("nan")


def compute_character_f0_map(
    *,
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    sae_splits: tuple[str, ...] = ("train", "validation"),
    clips_per_char: int = 2,
    max_workers: int = 8,
) -> dict[str, dict]:
    """Estimate robust median F0 per character across `clips_per_char` moderate-length clips."""
    by_char: dict[str, list[dict]] = defaultdict(list)
    for row in read_jsonl(dataset_root / "manifest.jsonl"):
        if row["sae_split"] in sae_splits:
            by_char[row["character_group"]].append(row)

    tasks = []
    meta = {}
    for char, rows in sorted(by_char.items()):
        ordered = sorted(rows, key=lambda r: abs(r["duration_seconds"] - 5.0))
        paths = [r["audio_path"] for r in ordered[:clips_per_char]]
        tasks.append((char, paths, str(dataset_root)))
        meta[char] = {"source": rows[0]["source"], "sae_split": rows[0]["sae_split"]}

    results: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for char, f0_med in pool.map(_estimate_char_f0, tasks, chunksize=8):
            if np.isfinite(f0_med):
                band = next(name for name, lo, hi in F0_BANDS if lo <= f0_med < hi)
                results[char] = {**meta[char], "f0_median_hz": round(f0_med, 1), "f0_band": band}
    return results


def select_f0_balanced_cohort(
    f0_map: dict[str, dict],
    *,
    sae_split: str,
    per_band: int,
    salt: str = "exp003",
    must_include: tuple[str, ...] = (),
) -> list[str]:
    """Select `per_band` characters from each of the 4 F0 bands deterministically."""
    by_band: dict[str, list[str]] = defaultdict(list)
    for char, info in f0_map.items():
        if info["sae_split"] == sae_split:
            by_band[info["f0_band"]].append(char)

    selected_by_band: dict[str, list[str]] = {name: [] for name, _, _ in F0_BANDS}
    for char in must_include:
        if char not in f0_map or f0_map[char]["sae_split"] != sae_split:
            raise ValueError(f"must_include character {char} missing from split {sae_split}")
        band = f0_map[char]["f0_band"]
        if char not in selected_by_band[band]:
            selected_by_band[band].append(char)

    selected: list[str] = []
    for name, _, _ in F0_BANDS:
        already = set(selected_by_band[name])
        pool = sorted(
            (c for c in by_band[name] if c not in already),
            key=lambda c: hashlib.sha256(f"{salt}|{sae_split}|{name}|{c}".encode()).digest(),
        )
        need = per_band - len(selected_by_band[name])
        if need < 0:
            raise ValueError(f"Too many must_include chars in band {name}")
        if len(pool) < need:
            raise ValueError(f"Band {name}/{sae_split} only has {len(pool) + len(already)} chars, need {per_band}")
        selected.extend(selected_by_band[name] + pool[:need])
    return sorted(selected)
