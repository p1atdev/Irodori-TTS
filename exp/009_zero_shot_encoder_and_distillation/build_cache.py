"""Pre-extract CSR-packed S_ref (bf16) + 5D voiced DSP anchor a_ref onto NVMe SSD cache.

Strictly touches `utterance_split == "train"` of `sae_split in {"train", "validation"}`
(928 train chars + 116 validation chars). `sae_split == "test"` (116 chars) remains sealed.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from exp.lib.data import SpeakerDataset, load_frozen_teacher
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, read_jsonl
from exp.lib.steering_eval import extract_voiced_acoustics, transform_orthogonal_concepts
from irodori_tts.palette_runtime import encode_reference

ROOT = Path(__file__).resolve().parent
EXP008 = ROOT.parent / "008_fullscale_disentangled_dictionary"


def _extract_one_clip_dsp(args: tuple[int, str]) -> tuple[int, dict[str, float]]:
    idx, path_str = args
    wav, sr = sf.read(path_str, dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)[: sr * 6]
    return idx, extract_voiced_acoustics(mono, sr)


def build_split_cache(
    *,
    split_name: str,
    char_names: list[str],
    teacher,
    concept_fit: dict,
    manifest_by_id: dict[str, tuple[str, float]],
    out_path: Path,
    max_ref_tokens: int = 126,
) -> dict:
    if out_path.exists():
        print(f"[{split_name}] Cache already exists at {out_path}, skipping.", flush=True)
        return {"skipped": True, "path": str(out_path)}

    t0 = time.perf_counter()
    ds = SpeakerDataset(DEFAULT_DATASET_ROOT, char_names, cache_mib=512)
    clip_records: list[tuple[int, int, str, str, float]] = []
    for c_i in range(len(char_names)):
        for r_idx in ds.splits["train"][c_i]:
            row = ds.rows[r_idx]
            rel_audio, dur_s = manifest_by_id[row["sample_id"]]
            audio_full = str(DEFAULT_DATASET_ROOT / rel_audio)
            clip_records.append((c_i, r_idx, row["latent_path"], audio_full, dur_s))
    n_clips = len(clip_records)
    print(f"[{split_name}] Extracting DSP + encode_reference for {n_clips} clips ({len(char_names)} chars)...", flush=True)

    # 1. Parallel CPU voiced-only DSP extraction
    raw_dsp: list[dict[str, float] | None] = [None] * n_clips
    tasks = [(i, rec[3]) for i, rec in enumerate(clip_records)]
    with ProcessPoolExecutor(max_workers=12) as pool:
        for i, va in pool.map(_extract_one_clip_dsp, tasks, chunksize=32):
            raw_dsp[i] = va
    z_ac, m_ac, _ = transform_orthogonal_concepts(raw_dsp, concept_fit, clip_z=3.0)
    valid_flag = m_ac.all(axis=1).astype(np.float32)[:, None]
    a_ref = np.concatenate([z_ac * valid_flag, valid_flag], axis=1).astype(np.float32)  # (N_clips, 5)
    f0_hz = np.array(
        [r["f0_hz"] if (r is not None and math.isfinite(r["f0_hz"])) else float("nan") for r in raw_dsp],
        dtype=np.float32,
    )
    t_dsp = time.perf_counter() - t0
    print(f"[{split_name}] DSP finished in {t_dsp:.1f}s (valid_ratio={valid_flag.mean():.4f})", flush=True)

    # 2. GPU encode_reference -> CSR packed bf16 tensor
    states_list: list[torch.Tensor] = []
    offsets = [0]
    with torch.inference_mode():
        for i, (_, _, lat_path, _, _) in enumerate(clip_records):
            lat = torch.load(lat_path, map_location="cpu", weights_only=True)
            if lat.ndim == 2:
                lat = lat.unsqueeze(0)
            st = encode_reference(teacher, lat)[0, :max_ref_tokens].to(dtype=torch.bfloat16).cpu()
            states_list.append(st)
            offsets.append(offsets[-1] + int(st.shape[0]))
            if (i + 1) % 5000 == 0 or i + 1 == n_clips:
                print(f"[{split_name}] Encoded {i + 1}/{n_clips} clips...", flush=True)

    states_packed = torch.cat(states_list, dim=0).contiguous()  # (TotalTok, 768) bf16
    payload = {
        "char_names": char_names,
        "states": states_packed,
        "offsets": torch.tensor(offsets, dtype=torch.int64),
        "char_idx": torch.tensor([r[0] for r in clip_records], dtype=torch.int64),
        "row_idx": torch.tensor([r[1] for r in clip_records], dtype=torch.int64),
        "durations": torch.tensor([r[4] for r in clip_records], dtype=torch.float32),
        "a_ref": torch.from_numpy(a_ref),
        "clip_f0_hz": torch.from_numpy(f0_hz),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)

    elapsed = time.perf_counter() - t0
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[{split_name}] Saved {out_path} ({size_mb:.1f} MiB, {elapsed:.1f}s total)", flush=True)
    return {
        "n_chars": len(char_names),
        "n_clips": n_clips,
        "total_tokens": int(states_packed.shape[0]),
        "size_mib": round(size_mb, 1),
        "valid_dsp_ratio": round(float(valid_flag.mean()), 4),
        "elapsed_seconds": round(elapsed, 1),
    }


def main() -> None:
    cfg = read_json(ROOT / "config.json")
    cohorts = read_json(EXP008 / "cohorts.json")
    concept_fit = read_json(EXP008 / "concept_stats.json")
    cache_dir = Path(cfg["ssd_cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    joint_names = [e["character"] for e in cohorts["joint"]]
    val_names = [e["character"] for e in cohorts["validation"]]
    assert len(joint_names) == 928 and len(val_names) == 116

    manifest_by_id = {
        r["sample_id"]: (r["audio_path"], float(r["duration_seconds"]))
        for r in read_jsonl(DEFAULT_DATASET_ROOT / "manifest.jsonl")
    }

    # Load frozen teacher once for encode_reference
    dummy_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, val_names[:4], cache_mib=64)
    teacher, _ = load_frozen_teacher(dummy_ds, precision="bf16", device="cuda")

    tr_info = build_split_cache(
        split_name="train928",
        char_names=joint_names,
        teacher=teacher,
        concept_fit=concept_fit,
        manifest_by_id=manifest_by_id,
        out_path=cache_dir / "train928_refs.pt",
    )
    va_info = build_split_cache(
        split_name="val116",
        char_names=val_names,
        teacher=teacher,
        concept_fit=concept_fit,
        manifest_by_id=manifest_by_id,
        out_path=cache_dir / "val116_refs.pt",
    )
    atomic_json(cache_dir / "meta.json", {"train928": tr_info, "val116": va_info})
    print("Exp 009 SSD reference cache ready!", flush=True)


if __name__ == "__main__":
    main()
