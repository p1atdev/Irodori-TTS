"""Prepare blind ground-truth speaker verification pairs (same vs different character)."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
DATASET = REPO / "data/speaker_inversion/dataset_v1"
ARTIFACTS = ROOT / "artifacts"
SEED = 20261206
TARGET_SR = 24000


def estimate_median_f0(audio: np.ndarray, sr: int) -> float:
    f0 = librosa.yin(audio, fmin=60.0, fmax=600.0, sr=sr)
    voiced = f0[np.isfinite(f0) & (f0 > 65.0) & (f0 < 580.0)]
    if len(voiced) < 5:
        return float("nan")
    return float(np.median(voiced))


def load_clip(rel_path: str) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(DATASET / rel_path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != TARGET_SR:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=TARGET_SR)
    peak = float(np.max(np.abs(mono)))
    if peak > 1e-6:
        mono = mono / peak * 0.85
    return mono.astype(np.float32), TARGET_SR


def main() -> None:
    rng = random.Random(SEED)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    by_char: dict[str, list[dict]] = defaultdict(list)
    with (DATASET / "manifest.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if 3.2 <= row["duration_seconds"] <= 5.5:
                by_char[row["character_group"]].append(row)

    # Filter characters with at least 2 clean clips in [3.2, 5.5] seconds.
    eligible_by_source: dict[str, list[str]] = defaultdict(list)
    for char, rows in sorted(by_char.items()):
        if len(rows) >= 2:
            eligible_by_source[rows[0]["source"]].append(char)

    sources = ["arknights", "fgo", "genshin", "eroge_v2"]
    used_chars: set[str] = set()
    pairs: list[dict] = []

    # 1. Four same-character pairs (one per source)
    for src in sources:
        candidates = [c for c in eligible_by_source[src] if c not in used_chars]
        char = rng.choice(candidates)
        used_chars.add(char)
        clip_a, clip_b = rng.sample(by_char[char], 2)
        pairs.append(
            {
                "same_character": True,
                "difficulty": "same_character",
                "source_a": src,
                "source_b": src,
                "char_a": char,
                "char_b": char,
                "clip_a": clip_a,
                "clip_b": clip_b,
            }
        )

    # 2. Sample a small pool of unused characters and estimate median F0 to construct
    #    both hard (similar-pitch same-source) and standard different-character pairs.
    pool: list[tuple[str, str, dict, float]] = []
    for src in sources:
        cands = [c for c in eligible_by_source[src] if c not in used_chars]
        for char in rng.sample(cands, min(10, len(cands))):
            clip = rng.choice(by_char[char])
            wav, sr = load_clip(clip["audio_path"])
            f0 = estimate_median_f0(wav, sr)
            if np.isfinite(f0):
                pool.append((src, char, clip, f0))

    # Two hard negatives: different characters from same source with closest F0 (< 25 Hz diff)
    hard_sources = ["arknights", "fgo"]
    for src in hard_sources:
        src_pool = [item for item in pool if item[0] == src and item[1] not in used_chars]
        best_pair = None
        best_diff = float("inf")
        for i in range(len(src_pool)):
            for j in range(i + 1, len(src_pool)):
                diff = abs(src_pool[i][3] - src_pool[j][3])
                if diff < best_diff:
                    best_diff = diff
                    best_pair = (src_pool[i], src_pool[j])
        assert best_pair is not None
        (sa, ca, cla, f0a), (sb, cb, clb, f0b) = best_pair
        used_chars.update([ca, cb])
        pairs.append(
            {
                "same_character": False,
                "difficulty": "hard_similar_pitch",
                "source_a": sa,
                "source_b": sb,
                "char_a": ca,
                "char_b": cb,
                "clip_a": cla,
                "clip_b": clb,
                "f0_diff_hz": abs(f0a - f0b),
            }
        )

    # Two standard negatives: different characters with distinct F0 (> 60 Hz diff)
    for src_a, src_b in [("genshin", "genshin"), ("eroge_v2", "arknights")]:
        pa = [item for item in pool if item[0] == src_a and item[1] not in used_chars]
        pb = [item for item in pool if item[0] == src_b and item[1] not in used_chars]
        best_pair = None
        for ia in pa:
            for ib in pb:
                if ia[1] == ib[1]:
                    continue
                if abs(ia[3] - ib[3]) > 60.0:
                    best_pair = (ia, ib)
                    break
            if best_pair is not None:
                break
        if best_pair is None:
            best_pair = (pa[0], pb[1] if pa[0][1] == pb[0][1] else pb[0])
        (sa, ca, cla, f0a), (sb, cb, clb, f0b) = best_pair
        used_chars.update([ca, cb])
        pairs.append(
            {
                "same_character": False,
                "difficulty": "different_character",
                "source_a": sa,
                "source_b": sb,
                "char_a": ca,
                "char_b": cb,
                "clip_a": cla,
                "clip_b": clb,
                "f0_diff_hz": abs(f0a - f0b),
            }
        )

    rng.shuffle(pairs)
    answer_key = []
    for idx, item in enumerate(pairs, start=1):
        pid = f"pair_{idx:02d}"
        wav_a, sr = load_clip(item["clip_a"]["audio_path"])
        wav_b, _ = load_clip(item["clip_b"]["audio_path"])
        path_a = ARTIFACTS / f"{pid}_a.wav"
        path_b = ARTIFACTS / f"{pid}_b.wav"
        sf.write(path_a, wav_a, sr)
        sf.write(path_b, wav_b, sr)
        answer_key.append(
            {
                "pair_id": pid,
                "same_character": item["same_character"],
                "difficulty": item["difficulty"],
                "char_a": item["char_a"],
                "char_b": item["char_b"],
                "source_a": item["source_a"],
                "source_b": item["source_b"],
                "text_a": item["clip_a"]["text"],
                "text_b": item["clip_b"]["text"],
                "f0_a_hz": round(estimate_median_f0(wav_a, sr), 1),
                "f0_b_hz": round(estimate_median_f0(wav_b, sr), 1),
                "wav_a": str(path_a),
                "wav_b": str(path_b),
            }
        )

    (ARTIFACTS / "answer_key.json").write_text(
        json.dumps(answer_key, ensure_ascii=False, indent=2) + "\n"
    )
    # Intentionally print only blind file paths, never labels.
    print(f"Prepared {len(answer_key)} blind pairs in {ARTIFACTS}")
    for entry in answer_key:
        print(f"  {entry['pair_id']}: {entry['wav_a']}  vs  {entry['wav_b']}")


if __name__ == "__main__":
    main()
