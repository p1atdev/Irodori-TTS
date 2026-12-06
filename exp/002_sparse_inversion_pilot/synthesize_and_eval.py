"""Synthesize unseen transfer voices, score objective similarity, and run feature-edit checks."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from exp.lib.data import SOURCES, SpeakerDataset, load_frozen_codec, load_frozen_teacher
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, read_jsonl, setup_deterministic
from exp.lib.sparse import SparseDictionaryBank
from exp.lib.synthesis import (
    acoustic_summary,
    mfcc_cosine,
    refiner_speaker_vector,
    save_wav,
    synthesize_from_tokens,
)

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "checkpoints"
ARTIFACTS = ROOT / "artifacts/listening"

CONDITIONS = (
    "mean_bias_k0",
    "dense_wc_128d",
    "posthoc_sae_encoder_k16",
    "posthoc_sae_nnomp_token_k16",
    "e2e_sparse_k16",
)


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\u3040-\u30ff\u4e00-\u9fff]+", "_", name).strip("_")[:60]


def pick_gt_clip(manifest_rows: list[dict], character: str) -> dict:
    test_rows = [r for r in manifest_rows if r["character_group"] == character and r["utterance_split"] == "test"]
    in_range = [r for r in test_rows if 2.8 <= r["duration_seconds"] <= 6.5]
    chosen = sorted(in_range or test_rows, key=lambda r: abs(r["duration_seconds"] - 4.5))[0]
    return chosen


def main() -> None:
    cfg = read_json(ROOT / "config.json")
    cohorts = read_json(ROOT / "cohorts.json")
    setup_deterministic(cfg["seed"] + 777)

    transfer_names: list[str] = cohorts["transfer"]
    # Pick 1 unseen transfer character per source (4 total)
    picked_indices: list[int] = []
    for src in SOURCES:
        idx = next(i for i, name in enumerate(transfer_names) if name.startswith(src + ":"))
        picked_indices.append(idx)

    manifest_rows = read_jsonl(DEFAULT_DATASET_ROOT / "manifest.jsonl")
    transfer_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, transfer_names, cache_mib=512)
    teacher, tokenizer = load_frozen_teacher(transfer_ds, precision=cfg["training"]["precision"], device="cuda")
    codec = load_frozen_codec(transfer_ds, device="cuda")

    cond_tokens = load_file(str(CKPT / "transfer_condition_tokens.safetensors"))
    syn_cfg = cfg["synthesis"]

    report_cases = []
    agg: dict[str, dict[str, list[float]]] = {
        c: {"refiner_cos_to_real": [], "refiner_cos_to_dense": [], "mfcc_cos_to_real": [], "mfcc_cos_to_dense": []}
        for c in CONDITIONS
    }

    for idx in picked_indices:
        char = transfer_names[idx]
        slug = f"{idx:02d}_{slugify(char)}"
        out_dir = ARTIFACTS / slug
        out_dir.mkdir(parents=True, exist_ok=True)

        gt_row = pick_gt_clip(manifest_rows, char)
        gt_wav, gt_sr = sf.read(DEFAULT_DATASET_ROOT / gt_row["audio_path"], dtype="float32", always_2d=True)
        gt_mono = gt_wav.mean(axis=1)
        save_wav(out_dir / "gt_real.wav", gt_mono, gt_sr)
        gt_vec = refiner_speaker_vector(teacher, codec, gt_mono, gt_sr)
        gt_ac = acoustic_summary(gt_mono, gt_sr)

        # Synthesize dense_wc_128d first to establish reference frame length & refiner vector
        wavs: dict[str, tuple[np.ndarray, int]] = {}
        vecs: dict[str, torch.Tensor] = {}
        acs: dict[str, dict] = {}
        fixed_frames = None

        # Run dense_wc_128d first so all comparisons use identical duration/seed for clean voice A/B
        ordered = ["dense_wc_128d"] + [c for c in CONDITIONS if c != "dense_wc_128d"]
        for cond in ordered:
            tokens = cond_tokens[cond][idx]
            wav, sr, frames = synthesize_from_tokens(
                teacher,
                tokenizer,
                codec,
                tokens,
                syn_cfg["text"],
                seed=syn_cfg["seed"],
                steps=syn_cfg["steps"],
                cfg_scale=syn_cfg["cfg_scale"],
                max_seconds=syn_cfg["max_seconds"],
                fixed_frames=fixed_frames,
            )
            if fixed_frames is None:
                fixed_frames = frames
            save_wav(out_dir / f"{cond}.wav", wav, sr)
            wavs[cond] = (wav, sr)
            vecs[cond] = refiner_speaker_vector(teacher, codec, wav, sr)
            acs[cond] = acoustic_summary(wav, sr)

        dense_wav, dense_sr = wavs["dense_wc_128d"]
        dense_vec = vecs["dense_wc_128d"]

        cond_report = {}
        for cond in CONDITIONS:
            w, sr = wavs[cond]
            r_real = float(F.cosine_similarity(vecs[cond][None], gt_vec[None]).item())
            r_dense = float(F.cosine_similarity(vecs[cond][None], dense_vec[None]).item())
            m_real = mfcc_cosine(w, sr, gt_mono, gt_sr)
            m_dense = mfcc_cosine(w, sr, dense_wav, dense_sr)
            agg[cond]["refiner_cos_to_real"].append(r_real)
            agg[cond]["refiner_cos_to_dense"].append(r_dense)
            agg[cond]["mfcc_cos_to_real"].append(m_real)
            agg[cond]["mfcc_cos_to_dense"].append(m_dense)
            cond_report[cond] = {
                "wav": str(out_dir / f"{cond}.wav"),
                "refiner_cos_to_real": round(r_real, 4),
                "refiner_cos_to_dense": round(r_dense, 4),
                "mfcc_cos_to_real": round(m_real, 4),
                "mfcc_cos_to_dense": round(m_dense, 4),
                "acoustics": acs[cond],
            }

        report_cases.append(
            {
                "index": idx,
                "character": char,
                "slug": slug,
                "gt_wav": str(out_dir / "gt_real.wav"),
                "gt_text": gt_row["text"],
                "gt_acoustics": gt_ac,
                "fixed_frames": fixed_frames,
                "conditions": cond_report,
            }
        )
        print(
            f"[SYN {slug}] refiner_cos_to_real: dense={cond_report['dense_wc_128d']['refiner_cos_to_real']:.3f} | "
            f"enc={cond_report['posthoc_sae_encoder_k16']['refiner_cos_to_real']:.3f} | "
            f"nnomp={cond_report['posthoc_sae_nnomp_token_k16']['refiner_cos_to_real']:.3f} | "
            f"e2e={cond_report['e2e_sparse_k16']['refiner_cos_to_real']:.3f}",
            flush=True,
        )

    # Single-feature edit sanity check on e2e_sparse_k16
    sp_state = load_file(str(CKPT / "transfer_sparse.safetensors"))
    mcfg = cfg["model"]
    sp_bank = SparseDictionaryBank(
        len(transfer_names),
        tokens=mcfg["tokens"],
        features=mcfg["features"],
        k=mcfg["k"],
        speaker_dim=mcfg["speaker_dim"],
        bottleneck_dim=mcfg["code_dim"],
        frozen_dict=sp_state["dictionary"],
        frozen_proj=sp_state["proj"],
        frozen_bias=sp_state["bias"],
    ).cuda().eval()
    z_all = sp_state["z"].cuda()

    # Pick base character (highest F0 among picked) and donor character (lowest F0 among picked)
    valid_cases = [c for c in report_cases if c["gt_acoustics"]["f0_median_hz"] is not None]
    valid_cases.sort(key=lambda c: c["gt_acoustics"]["f0_median_hz"])
    low_case, high_case = valid_cases[0], valid_cases[-1]
    base_idx, donor_idx = high_case["index"], low_case["index"]

    z_base = z_all[base_idx].clone()
    z_donor = z_all[donor_idx].clone()
    top_base_feat = int(torch.argmax(z_base).item())
    # Donor's strongest feature that is inactive in base
    donor_only = z_donor.clone()
    donor_only[z_base > 0] = 0.0
    top_donor_feat = int(torch.argmax(donor_only).item())
    donor_val = float(z_donor[top_donor_feat].item())

    edit_dir = ARTIFACTS / "feature_edits"
    edit_dir.mkdir(parents=True, exist_ok=True)
    edit_specs = {
        "base": z_base,
        "zero_top_base": z_base.clone().index_fill(0, torch.tensor([top_base_feat], device="cuda"), 0.0),
        "add_donor_1x": z_base.clone().index_put(
            (torch.tensor([top_donor_feat], device="cuda"),), torch.tensor([donor_val], device="cuda")
        ),
        "add_donor_2x": z_base.clone().index_put(
            (torch.tensor([top_donor_feat], device="cuda"),), torch.tensor([2.0 * donor_val], device="cuda")
        ),
        "swap_top3_donor": z_base.clone(),
    }
    # For swap_top3_donor: add top-3 donor-only features at 1.5x strength
    top3_donor = torch.topk(donor_only, k=3).indices
    for fi in top3_donor:
        edit_specs["swap_top3_donor"][fi] = 1.5 * z_donor[fi]

    edit_results = {
        "base_character": high_case["character"],
        "base_gt_f0_hz": high_case["gt_acoustics"]["f0_median_hz"],
        "donor_character": low_case["character"],
        "donor_gt_f0_hz": low_case["gt_acoustics"]["f0_median_hz"],
        "top_base_feature": top_base_feat,
        "top_donor_feature": top_donor_feat,
        "donor_strength": round(donor_val, 4),
        "top3_donor_features": top3_donor.tolist(),
        "samples": {},
    }
    edit_frames = high_case["fixed_frames"]
    for name, z_vec in edit_specs.items():
        tokens = sp_bank.decode_sparse(z_vec[None])[0]
        wav, sr, _ = synthesize_from_tokens(
            teacher,
            tokenizer,
            codec,
            tokens,
            syn_cfg["text"],
            seed=syn_cfg["seed"],
            steps=syn_cfg["steps"],
            cfg_scale=syn_cfg["cfg_scale"],
            max_seconds=syn_cfg["max_seconds"],
            fixed_frames=edit_frames,
        )
        out_path = edit_dir / f"{name}.wav"
        save_wav(out_path, wav, sr)
        ac = acoustic_summary(wav, sr)
        edit_results["samples"][name] = {"wav": str(out_path), "acoustics": ac}
        print(f"[EDIT {name:16s}] f0={ac['f0_median_hz']} Hz, centroid={ac['spectral_centroid_hz']} Hz", flush=True)

    summary = {
        "mean_scores": {
            cond: {metric: round(float(np.mean(vals)), 4) for metric, vals in mdict.items()}
            for cond, mdict in agg.items()
        },
        "cases": report_cases,
        "feature_edits": edit_results,
    }
    atomic_json(ROOT / "synthesis_eval.json", summary)
    print("\nSaved synthesis evaluation to", ROOT / "synthesis_eval.json", flush=True)


if __name__ == "__main__":
    main()
