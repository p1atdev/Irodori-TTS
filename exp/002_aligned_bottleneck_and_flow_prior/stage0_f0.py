#!/usr/bin/env python3
"""Stage 0: Pre-aggregate per-character median F0 and 4-band balanced weights for 928 train speakers."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exp.lib.eval_sref import F0_BANDS
from exp.lib.paths import (
    AUDIO_MANIFEST_PATH,
    CACHED_TRAINING_MANIFEST_PATH,
    DATASET_ROOT,
    OUTPUTS_ROOT,
)

OUT_DIR = OUTPUTS_ROOT / "002_aligned_bottleneck_and_flow_prior"
DEFAULT_OUTPUT_JSON = OUT_DIR / "train_char_f0.json"


def assign_f0_band(f0_hz: float) -> tuple[int, str]:
    """Map median F0 (Hz) to (band_idx, band_name) using F0_BANDS."""
    for idx, (name, lo, hi) in enumerate(F0_BANDS):
        if lo <= f0_hz < hi:
            return idx, name
    return len(F0_BANDS) - 1, F0_BANDS[-1][0]


def _extract_voiced_f0(audio_path: str) -> list[float]:
    wav, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)
    if mono.size == 0 or not np.isfinite(mono).all():
        return []
    if int(sr) != 16000:
        mono = librosa.resample(mono, orig_sr=int(sr), target_sr=16000)
    if mono.shape[0] < 2048:
        mono = np.pad(mono, (0, 2048 - mono.shape[0]))
    f0 = librosa.yin(
        mono,
        fmin=60.0,
        fmax=580.0,
        sr=16000,
        frame_length=2048,
        hop_length=512,
    )
    frame_rms = librosa.feature.rms(y=mono, frame_length=2048, hop_length=512)[0]
    n = min(len(f0), len(frame_rms))
    f0 = f0[:n]
    frame_rms = frame_rms[:n]
    mask = np.isfinite(f0) & (f0 >= 65.0) & (f0 <= 560.0) & (frame_rms > 0.01)
    return f0[mask].astype(np.float32).tolist()


def _measure_character_f0(task: tuple[str, list[str]]) -> tuple[str, float, int]:
    char_group, audio_paths = task
    voiced_vals: list[float] = []
    # Try first 3 utterances; extend up to 8 only if voiced frames are scarce.
    for path in audio_paths[:3]:
        try:
            voiced_vals.extend(_extract_voiced_f0(path))
        except Exception:
            continue
    if len(voiced_vals) < 10:
        for path in audio_paths[3:8]:
            try:
                voiced_vals.extend(_extract_voiced_f0(path))
            except Exception:
                continue
            if len(voiced_vals) >= 15:
                break
    if not voiced_vals:
        return char_group, float("nan"), 0
    return char_group, float(np.median(voiced_vals)), len(voiced_vals)


def run_stage0(
    *,
    output_json: Path = DEFAULT_OUTPUT_JSON,
    workers: int = 8,
    utts_per_char: int = 3,
    force: bool = False,
) -> dict:
    if output_json.is_file() and not force:
        return json.loads(output_json.read_text())

    t0 = time.time()
    train_chars_set: set[str] = set()
    with open(CACHED_TRAINING_MANIFEST_PATH) as f:
        for line in f:
            row = json.loads(line)
            if row["sae_split"] == "train":
                train_chars_set.add(row["character_group"])
    train_chars = sorted(train_chars_set)
    print(f"[stage0] Found {len(train_chars)} train characters.", flush=True)

    # Collect candidate audio paths from AUDIO_MANIFEST_PATH (train utterances preferred)
    by_char: dict[str, list[tuple[int, float, str, str]]] = defaultdict(list)
    with open(AUDIO_MANIFEST_PATH) as f:
        for line in f:
            row = json.loads(line)
            cg = row["character_group"]
            if cg not in train_chars_set:
                continue
            dur = float(row.get("duration_seconds", 0.0))
            split_rank = 0 if row.get("utterance_split") == "train" else 1
            dur_rank = 0 if 2.0 <= dur <= 10.0 else 1
            by_char[cg].append(
                (split_rank, dur_rank, abs(dur - 4.5), str(DATASET_ROOT / row["audio_path"]))
            )

    tasks: list[tuple[str, list[str]]] = []
    for cg in train_chars:
        items = sorted(by_char[cg], key=lambda x: (x[0], x[1], x[2], x[3]))
        paths = [x[3] for x in items[: max(utts_per_char, 8)]]
        tasks.append((cg, paths))

    results_map: dict[str, tuple[float, int]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_measure_character_f0, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futures), start=1):
            cg, med_f0, n_frames = fut.result()
            results_map[cg] = (med_f0, n_frames)
            if idx % 200 == 0 or idx == len(tasks):
                print(f"[stage0]   measured {idx}/{len(tasks)} ({time.time() - t0:.1f}s)", flush=True)

    band_counts: Counter[str] = Counter()
    valid_f0s = [v[0] for v in results_map.values() if np.isfinite(v[0])]
    fallback_f0 = float(np.median(valid_f0s)) if valid_f0s else 220.0

    char_entries: dict[str, dict] = {}
    for cg in train_chars:
        med_f0, n_frames = results_map[cg]
        is_fallback = not np.isfinite(med_f0)
        f0_used = fallback_f0 if is_fallback else float(med_f0)
        band_idx, band_name = assign_f0_band(f0_used)
        band_counts[band_name] += 1
        char_entries[cg] = {
            "character_group": cg,
            "f0_median_hz": round(f0_used, 2),
            "voiced_frames": int(n_frames),
            "is_fallback": bool(is_fallback),
            "band_idx": int(band_idx),
            "band_name": band_name,
        }

    num_chars = len(train_chars)
    num_bands = len(F0_BANDS)
    # Inverse-frequency weights normalized so each band has total weight == num_chars / num_bands (mean=1.0).
    band_weights = {
        name: (float(num_chars) / float(num_bands)) / float(max(1, band_counts[name]))
        for name, _, _ in F0_BANDS
    }
    band_probs = {
        name: 1.0 / float(num_bands) for name, _, _ in F0_BANDS
    }
    for cg, entry in char_entries.items():
        bname = entry["band_name"]
        entry["sampling_weight"] = float(band_weights[bname])

    summary = {
        "num_characters": num_chars,
        "elapsed_sec": round(time.time() - t0, 2),
        "band_counts": {name: int(band_counts[name]) for name, _, _ in F0_BANDS},
        "band_ratios": {
            name: round(band_counts[name] / max(1, num_chars), 4) for name, _, _ in F0_BANDS
        },
        "band_inverse_freq_weights": {
            name: round(band_weights[name], 6) for name, _, _ in F0_BANDS
        },
        "target_band_probs": band_probs,
        "characters": char_entries,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"[stage0] Band counts: {summary['band_counts']}", flush=True)
    print(f"[stage0] Band weights: {summary['band_inverse_freq_weights']}", flush=True)
    print(f"[stage0] Saved to {output_json} in {summary['elapsed_sec']}s", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 F0 band aggregation for 928 train chars.")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run_stage0(output_json=args.output_json, workers=args.workers, force=args.force)


if __name__ == "__main__":
    main()
