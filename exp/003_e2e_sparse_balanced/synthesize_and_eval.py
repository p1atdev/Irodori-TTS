"""Synthesize all 16 unseen F0-balanced transfer voices + multi-clip GT refs & feature edits."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file

from exp.lib.data import SpeakerDataset, load_frozen_codec, load_frozen_teacher
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, read_jsonl, setup_deterministic
from exp.lib.sparse import SparseDictionaryBank
from exp.lib.synthesis import acoustic_summary, mfcc_cosine, save_wav, synthesize_from_tokens

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "checkpoints"
ARTIFACTS = ROOT / "artifacts/listening"

CONDITIONS = (
    "train_mean_k0",
    "dense_wc_128d",
    "posthoc_sae_encoder_k32",
    "posthoc_sae_nnomp_token_k32",
    "e2e_sparse_k32",
)


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\u3040-\u30ff\u4e00-\u9fff]+", "_", name).strip("_")[:60]


def main() -> None:
    cfg = read_json(ROOT / "config.json")
    cohorts = read_json(ROOT / "cohorts.json")
    setup_deterministic(cfg["seed"] + 777)

    transfer_entries = cohorts["transfer"]
    transfer_names = [e["character"] for e in transfer_entries]

    manifest_rows = read_jsonl(DEFAULT_DATASET_ROOT / "manifest.jsonl")
    by_char_test: dict[str, list[dict]] = {c: [] for c in transfer_names}
    for row in manifest_rows:
        if row["character_group"] in by_char_test and row["utterance_split"] == "test":
            by_char_test[row["character_group"]].append(row)

    transfer_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, transfer_names, cache_mib=512)
    teacher, tokenizer = load_frozen_teacher(transfer_ds, precision=cfg["training"]["precision"], device="cuda")
    codec = load_frozen_codec(transfer_ds, device="cuda")

    cond_tokens = load_file(str(CKPT / "transfer_condition_tokens.safetensors"))
    syn_cfg = cfg["synthesis"]

    cases = []
    agg_f0_err: dict[str, list[float]] = {c: [] for c in CONDITIONS}
    agg_mfcc: dict[str, list[float]] = {c: [] for c in CONDITIONS}

    for idx, entry in enumerate(transfer_entries):
        char = entry["character"]
        slug = f"{idx:02d}_{entry['f0_band']}_{slugify(char)}"
        out_dir = ARTIFACTS / slug
        out_dir.mkdir(parents=True, exist_ok=True)

        # Export all held-out test clips (up to 4) for multi-clip ECAPA gallery
        test_rows = sorted(by_char_test[char], key=lambda r: abs(r["duration_seconds"] - 5.0))[:4]
        gt_paths = []
        gt_monos = []
        for j, r in enumerate(test_rows):
            wav, sr = sf.read(DEFAULT_DATASET_ROOT / r["audio_path"], dtype="float32", always_2d=True)
            mono = wav.mean(axis=1)
            p = out_dir / f"gt_real_{j}.wav"
            save_wav(p, mono, sr)
            gt_paths.append(str(p))
            gt_monos.append((mono, sr))
        gt_ac = acoustic_summary(gt_monos[0][0], gt_monos[0][1])

        fixed_frames = None
        cond_report = {}
        ordered = ["dense_wc_128d"] + [c for c in CONDITIONS if c != "dense_wc_128d"]
        for cond in ordered:
            wav, sr, frames = synthesize_from_tokens(
                teacher,
                tokenizer,
                codec,
                cond_tokens[cond][idx],
                syn_cfg["text"],
                seed=syn_cfg["seed"],
                steps=syn_cfg["steps"],
                cfg_scale=syn_cfg["cfg_scale"],
                max_seconds=syn_cfg["max_seconds"],
                fixed_frames=fixed_frames,
            )
            if fixed_frames is None:
                fixed_frames = frames
            wav_path = out_dir / f"{cond}.wav"
            save_wav(wav_path, wav, sr)
            ac = acoustic_summary(wav, sr)
            mc = mfcc_cosine(wav, sr, gt_monos[0][0], gt_monos[0][1])
            agg_mfcc[cond].append(mc)
            if ac["f0_median_hz"] is not None and entry["f0_median_hz"] > 0:
                semitones = abs(12.0 * np.log2(ac["f0_median_hz"] / entry["f0_median_hz"]))
                agg_f0_err[cond].append(float(semitones))
            else:
                semitones = None
            cond_report[cond] = {
                "wav": str(wav_path),
                "mfcc_cos_to_real": round(mc, 4),
                "f0_err_semitones": round(float(semitones), 2) if semitones is not None else None,
                "acoustics": ac,
            }

        cases.append(
            {
                "index": idx,
                "character": char,
                "f0_band": entry["f0_band"],
                "catalog_f0_hz": entry["f0_median_hz"],
                "slug": slug,
                "gt_wav": gt_paths[0],
                "gt_wavs": gt_paths,
                "gt_text": test_rows[0]["text"],
                "gt_acoustics": gt_ac,
                "fixed_frames": fixed_frames,
                "conditions": cond_report,
            }
        )
        print(
            f"[SYN {slug:45s}] gt_f0={entry['f0_median_hz']:5.1f} | "
            f"dense={cond_report['dense_wc_128d']['acoustics']['f0_median_hz']} | "
            f"enc={cond_report['posthoc_sae_encoder_k32']['acoustics']['f0_median_hz']} | "
            f"nnomp={cond_report['posthoc_sae_nnomp_token_k32']['acoustics']['f0_median_hz']} | "
            f"e2e={cond_report['e2e_sparse_k32']['acoustics']['f0_median_hz']}",
            flush=True,
        )

    summary = {
        "mean_scores": {
            cond: {
                "mean_f0_err_semitones": round(float(np.mean(agg_f0_err[cond])), 3),
                "median_f0_err_semitones": round(float(np.median(agg_f0_err[cond])), 3),
                "mean_mfcc_cos_to_real": round(float(np.mean(agg_mfcc[cond])), 4),
            }
            for cond in CONDITIONS
        },
        "cases": cases,
    }
    atomic_json(ROOT / "synthesis_eval.json", summary)
    print("\nSaved synthesis evaluation to", ROOT / "synthesis_eval.json", flush=True)


if __name__ == "__main__":
    main()
