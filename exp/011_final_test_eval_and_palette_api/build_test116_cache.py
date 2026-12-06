"""Unseal `sae_split == "test"` (116 chars) ONCE and build locked SSD cache, gallery, and cohorts.

- Reference cache (`test116_refs.pt`): strictly from `utterance_split == "train"`.
- ECAPA gallery (`artifacts/test116_gallery.json`): strictly from `utterance_split == "test"` (3 clips closest to 5.0s).
- Voiced acoustics (`artifacts/test116_voiced_acoustics.json`): strictly from `utterance_split == "train"`,
  transformed with frozen `exp/008/concept_stats.json` (zero refitting!).
- Steering anchors: deterministically 1 speaker per F0 band closest to band median F0 (preferring clean studio
  speakers where available? No — strictly deterministic closest-to-band-median F0 across all test116 chars,
  and also recording band-median studio fallback if needed — strictly deterministic, zero cherry-picking!).
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from exp.lib.data import SpeakerDataset, load_frozen_teacher
from exp.lib.f0_cohort import F0_BANDS
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, read_jsonl
from exp.lib.steering_eval import extract_voiced_acoustics, transform_orthogonal_concepts
from irodori_tts.palette_runtime import encode_reference

ROOT = Path(__file__).resolve().parent
EXP008 = ROOT.parent / "008_fullscale_disentangled_dictionary"
ARTIFACTS = ROOT / "artifacts"


def _extract_one_clip_dsp(args: tuple[int, str]) -> tuple[int, dict[str, float]]:
    idx, path_str = args
    wav, sr = sf.read(path_str, dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)[: sr * 6]
    return idx, extract_voiced_acoustics(mono, sr)


def _assign_band(f0_hz: float) -> str:
    if not math.isfinite(f0_hz):
        return "mid_low"
    for name, lo, hi in F0_BANDS:
        if lo <= f0_hz < hi:
            return name
    return F0_BANDS[-1][0]


def main() -> None:
    cfg = read_json(ROOT / "config.json")
    concept_fit = read_json(EXP008 / "concept_stats.json")
    cache_dir = Path(cfg["ssd_test_cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    # Strictly partition manifest rows for sae_split == "test"
    by_char_train: dict[str, list[dict]] = defaultdict(list)
    by_char_test: dict[str, list[dict]] = defaultdict(list)
    manifest_by_id: dict[str, tuple[str, float]] = {}

    for row in read_jsonl(DEFAULT_DATASET_ROOT / "manifest.jsonl"):
        manifest_by_id[row["sample_id"]] = (row["audio_path"], float(row["duration_seconds"]))
        if row["sae_split"] != "test":
            continue
        if row["utterance_split"] == "train":
            by_char_train[row["character_group"]].append(row)
        elif row["utterance_split"] == "test":
            by_char_test[row["character_group"]].append(row)

    test_names = sorted(by_char_train.keys())
    assert len(test_names) == 116, f"Expected 116 test chars, got {len(test_names)}"
    assert set(test_names) == set(by_char_test.keys())

    # 1. Build locked 116-char ECAPA gallery strictly from utterance_split == "test"
    gallery_116: dict[str, list[str]] = {}
    for char in test_names:
        picked = sorted(by_char_test[char], key=lambda r: (abs(r["duration_seconds"] - 5.0), r["sample_id"]))[:3]
        gallery_116[char] = [str(DEFAULT_DATASET_ROOT / r["audio_path"]) for r in picked]
    atomic_json(ARTIFACTS / "test116_gallery.json", gallery_116)
    print(f"[test116] Built held-out ECAPA gallery ({len(gallery_116)} chars x up to 3 test clips).", flush=True)

    # 2. Extract voiced DSP + encode_reference for all train-split clips of test116
    out_cache = cache_dir / "test116_refs.pt"
    t0 = time.perf_counter()
    ds = SpeakerDataset(DEFAULT_DATASET_ROOT, test_names, cache_mib=256)
    clip_records: list[tuple[int, int, str, str, float]] = []
    for c_i in range(len(test_names)):
        for r_idx in ds.splits["train"][c_i]:
            row = ds.rows[r_idx]
            rel_audio, dur_s = manifest_by_id[row["sample_id"]]
            audio_full = str(DEFAULT_DATASET_ROOT / rel_audio)
            clip_records.append((c_i, r_idx, row["latent_path"], audio_full, dur_s))
    n_clips = len(clip_records)
    print(f"[test116] Extracting voiced DSP for {n_clips} train-split clips across 116 test chars...", flush=True)

    raw_dsp: list[dict[str, float]] = [None] * n_clips  # type: ignore[list-item]
    tasks = [(i, rec[3]) for i, rec in enumerate(clip_records)]
    with ProcessPoolExecutor(max_workers=12) as pool:
        for i, va in pool.map(_extract_one_clip_dsp, tasks, chunksize=32):
            raw_dsp[i] = va

    z_ac, m_ac, _ = transform_orthogonal_concepts(raw_dsp, concept_fit, clip_z=3.0)
    valid_flag = m_ac.all(axis=1).astype(np.float32)[:, None]
    a_ref = np.concatenate([z_ac * valid_flag, valid_flag], axis=1).astype(np.float32)
    f0_hz = np.array(
        [r["f0_hz"] if math.isfinite(r["f0_hz"]) else float("nan") for r in raw_dsp],
        dtype=np.float32,
    )

    # Per-character aggregated voiced acoustics from train clips (matches exp/008 protocol)
    char_va: dict[str, dict[str, float]] = {}
    by_ci_va: dict[int, list[dict[str, float]]] = defaultdict(list)
    for rec, va in zip(clip_records, raw_dsp):
        if math.isfinite(va["f0_hz"]):
            by_ci_va[rec[0]].append(va)
    for c_i, char in enumerate(test_names):
        rows_va = by_ci_va[c_i]
        if rows_va:
            med_f0 = float(np.median([r["f0_hz"] for r in rows_va]))
            char_va[char] = {
                "f0_hz": med_f0,
                "log_f0": float(np.log2(max(med_f0, 1.0))),
                "voiced_centroid_hz": float(np.median([r["voiced_centroid_hz"] for r in rows_va])),
                "voiced_log_flatness": float(np.median([r["voiced_log_flatness"] for r in rows_va])),
                "f0_iqr_st": float(np.median([r["f0_iqr_st"] for r in rows_va])),
            }
        else:
            char_va[char] = {
                "f0_hz": float("nan"),
                "log_f0": float("nan"),
                "voiced_centroid_hz": float("nan"),
                "voiced_log_flatness": float("nan"),
                "f0_iqr_st": float("nan"),
            }
    atomic_json(ARTIFACTS / "test116_voiced_acoustics.json", char_va)

    # Build cohorts + strictly deterministic 4 F0-band-stratified steering anchors
    entries = []
    for char in test_names:
        f0 = char_va[char]["f0_hz"]
        band = _assign_band(f0)
        entries.append(
            {
                "character": char,
                "source": char.split(":")[0],
                "sae_split": "test",
                "f0_median_hz": round(float(f0), 2) if math.isfinite(f0) else None,
                "f0_band": band,
            }
        )

    # Deterministic anchor rule: closest to each F0 band's median F0 across test116
    steering_anchors = []
    for band_name, _, _ in F0_BANDS:
        band_entries = [e for e in entries if e["f0_band"] == band_name and e["f0_median_hz"] is not None]
        band_med = float(np.median([e["f0_median_hz"] for e in band_entries]))
        best = min(band_entries, key=lambda e: (abs(e["f0_median_hz"] - band_med), e["character"]))
        steering_anchors.append(best["character"])

    atomic_json(
        ROOT / "test116_cohorts.json",
        {
            "bands": [n for n, _, _ in F0_BANDS],
            "test_count": len(entries),
            "steering_anchors_4band": steering_anchors,
            "steering_2d_anchors": [steering_anchors[1], steering_anchors[2]],
            "test": entries,
        },
    )
    print(f"[test116] Deterministic 4-band steering anchors: {steering_anchors}", flush=True)

    if out_cache.exists():
        print(f"[test116] SSD cache already exists at {out_cache}, skipping GPU encode_reference.", flush=True)
        return

    teacher, _ = load_frozen_teacher(ds, precision="bf16", device="cuda")
    states_list: list[torch.Tensor] = []
    offsets = [0]
    with torch.inference_mode():
        for i, (_, _, lat_path, _, _) in enumerate(clip_records):
            lat = torch.load(lat_path, map_location="cpu", weights_only=True)
            if lat.ndim == 2:
                lat = lat.unsqueeze(0)
            st = encode_reference(teacher, lat)[0, :126].to(dtype=torch.bfloat16).cpu()
            states_list.append(st)
            offsets.append(offsets[-1] + int(st.shape[0]))
            if (i + 1) % 1000 == 0 or i + 1 == n_clips:
                print(f"[test116] Encoded {i + 1}/{n_clips} clips...", flush=True)

    states_packed = torch.cat(states_list, dim=0).contiguous()
    payload = {
        "char_names": test_names,
        "states": states_packed,
        "offsets": torch.tensor(offsets, dtype=torch.int64),
        "char_idx": torch.tensor([r[0] for r in clip_records], dtype=torch.int64),
        "row_idx": torch.tensor([r[1] for r in clip_records], dtype=torch.int64),
        "durations": torch.tensor([r[4] for r in clip_records], dtype=torch.float32),
        "a_ref": torch.from_numpy(a_ref),
        "clip_f0_hz": torch.from_numpy(f0_hz),
    }
    tmp = out_cache.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(out_cache)
    elapsed = time.perf_counter() - t0
    size_mb = out_cache.stat().st_size / (1024 * 1024)
    atomic_json(
        cache_dir / "meta.json",
        {
            "n_chars": len(test_names),
            "n_clips": n_clips,
            "total_tokens": int(states_packed.shape[0]),
            "size_mib": round(size_mb, 1),
            "valid_dsp_ratio": round(float(valid_flag.mean()), 4),
            "elapsed_seconds": round(elapsed, 1),
        },
    )
    print(f"[test116] Saved {out_cache} ({size_mb:.1f} MiB, {elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
