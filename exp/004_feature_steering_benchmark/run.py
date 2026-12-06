"""Probe acoustic meanings and benchmark causal feature steering on exp/003 dictionaries.

Compares:
  1. `e2e_sparse_k32` (End-to-End Sparse Dictionary Inversion from exp/003)
  2. `posthoc_sae_nnomp_token_k32` (Dense W/C + Post-hoc TopK SAE + W-weighted NN-OMP from exp/003)

Zero test-character leakage: feature selection for each acoustic attribute uses ONLY
the 80 joint training characters, then causal steering is evaluated on 4 diverse
unseen transfer characters (high_female, mid_high, mid_low, low_male).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file
from scipy.stats import pearsonr, spearmanr

from exp.lib.data import SpeakerDataset, load_frozen_codec, load_frozen_teacher
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, read_jsonl, setup_deterministic
from exp.lib.sparse import (
    SparseDictionaryBank,
    fit_code_topk_sae,
    sparse_encode_nnomp,
)
from exp.lib.synthesis import acoustic_summary, save_wav, synthesize_from_tokens

ROOT = Path(__file__).resolve().parent
EXP003 = ROOT.parent / "003_e2e_sparse_balanced"
ARTIFACTS = ROOT / "artifacts"


def _extract_char_acoustics(args: tuple[str, list[str], str]) -> tuple[str, dict[str, float]]:
    char, rel_paths, ds_root = args
    root = Path(ds_root)
    f0_meds, f0_iqrs, centroids, flatness_vals, rolloffs = [], [], [], [], []
    for rel in rel_paths:
        wav, sr = sf.read(str(root / rel), dtype="float32", always_2d=True)
        mono = wav.mean(axis=1)
        if sr != 24000:
            mono = librosa.resample(mono, orig_sr=sr, target_sr=24000)
            sr = 24000
        mono = mono[: sr * 6]
        f0 = librosa.yin(mono, fmin=60.0, fmax=580.0, sr=sr)
        voiced = f0[np.isfinite(f0) & (f0 > 65.0) & (f0 < 560.0)]
        if len(voiced) >= 5:
            f0_meds.append(float(np.median(voiced)))
            f0_iqrs.append(float(np.percentile(voiced, 75) - np.percentile(voiced, 25)))
        centroids.append(float(np.median(librosa.feature.spectral_centroid(y=mono, sr=sr))))
        flatness_vals.append(float(np.median(librosa.feature.spectral_flatness(y=mono))))
        rolloffs.append(float(np.median(librosa.feature.spectral_rolloff(y=mono, sr=sr))))
    return char, {
        "log_f0": float(np.log2(np.median(f0_meds))) if f0_meds else float("nan"),
        "f0_hz": float(np.median(f0_meds)) if f0_meds else float("nan"),
        "f0_iqr_hz": float(np.median(f0_iqrs)) if f0_iqrs else float("nan"),
        "centroid_hz": float(np.median(centroids)),
        "flatness": float(np.median(flatness_vals)),
        "rolloff_hz": float(np.median(rolloffs)),
    }


def compute_joint_acoustics(joint_names: list[str]) -> dict[str, dict[str, float]]:
    cache = ARTIFACTS / "joint_acoustics.json"
    if cache.exists():
        return read_json(cache)
    by_char: dict[str, list[dict]] = defaultdict(list)
    joint_set = set(joint_names)
    for row in read_jsonl(DEFAULT_DATASET_ROOT / "manifest.jsonl"):
        if row["character_group"] in joint_set and row["utterance_split"] == "train":
            by_char[row["character_group"]].append(row)
    tasks = []
    for char in joint_names:
        ordered = sorted(by_char[char], key=lambda r: abs(r["duration_seconds"] - 5.0))
        tasks.append((char, [r["audio_path"] for r in ordered[:3]], str(DEFAULT_DATASET_ROOT)))
    out = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for char, metrics in pool.map(_extract_char_acoustics, tasks, chunksize=4):
            out[char] = metrics
    atomic_json(cache, out)
    return out


def probe_features(Z: np.ndarray, acoustics: list[dict[str, float]], min_active: int = 5) -> dict:
    """Rank features by Pearson/Spearman correlation with acoustic attributes on joint chars."""
    attrs = ("log_f0", "centroid_hz", "flatness", "f0_iqr_hz")
    report: dict[str, list[dict]] = {}
    active_counts = (Z > 0).sum(axis=0)
    stds = Z.std(axis=0)
    pos_means = np.array([Z[Z[:, f] > 0, f].mean() if active_counts[f] > 0 else 0.0 for f in range(Z.shape[1])])

    for attr in attrs:
        y = np.array([a[attr] for a in acoustics], dtype=np.float64)
        valid = np.isfinite(y)
        entries = []
        for f in range(Z.shape[1]):
            if active_counts[f] < min_active or stds[f] < 1e-8:
                continue
            r, p = pearsonr(Z[valid, f], y[valid])
            rho, _ = spearmanr(Z[valid, f], y[valid])
            if np.isfinite(r):
                entries.append(
                    {
                        "feature": int(f),
                        "pearson_r": round(float(r), 4),
                        "spearman_rho": round(float(rho), 4),
                        "p_value": float(p),
                        "active_chars": int(active_counts[f]),
                        "pos_mean": round(float(pos_means[f]), 4),
                        "pos_p90": round(float(np.percentile(Z[Z[:, f] > 0, f], 90)), 4),
                    }
                )
        entries.sort(key=lambda e: abs(e["pearson_r"]), reverse=True)
        pos_top = [e for e in entries if e["pearson_r"] > 0][:5]
        neg_top = [e for e in entries if e["pearson_r"] < 0][:5]
        report[attr] = {
            "top_positive": pos_top,
            "top_negative": neg_top,
            "max_abs_pearson": round(max((abs(e["pearson_r"]) for e in entries), default=0.0), 4),
            "n_strong_r_ge_0_35": sum(1 for e in entries if abs(e["pearson_r"]) >= 0.35),
        }
    return report


def rebuild_posthoc_sae_from_003(cfg003: dict, joint_dense: dict, transfer_dense: dict):
    """Deterministically refit 003's post-hoc SAE on joint_dense C (takes <2s on GPU)."""
    setup_deterministic(cfg003["seed"])
    c_train = joint_dense["C"].cuda()
    c_val = transfer_dense["C"].cuda()
    W = joint_dense["W"].cuda()
    scfg = cfg003["posthoc_sae"]
    sae, info = fit_code_topk_sae(
        c_train,
        c_val,
        features=cfg003["model"]["features"],
        k=cfg003["model"]["k"],
        steps=scfg["steps"],
        batch_size=scfg["batch_size"],
        lr=scfg["lr"],
        eval_every=scfg["eval_every"],
        seed=cfg003["seed"] + 10,
    )

    W_flat = W.permute(1, 0, 2).reshape(cfg003["model"]["code_dim"], -1).double()
    eigvals, eigvecs = torch.linalg.eigh((W_flat @ W_flat.T).float())
    M_token = (eigvals.clamp_min(0.0).sqrt()[:, None] * eigvecs.T).cuda()

    with torch.no_grad():
        z_joint = sparse_encode_nnomp(c_train, sae.decoder_rows(), sae.bias, k=cfg003["model"]["k"], metric_matrix=M_token)
        z_trans = sparse_encode_nnomp(c_val, sae.decoder_rows(), sae.bias, k=cfg003["model"]["k"], metric_matrix=M_token)
    return sae, W, z_joint, z_trans, info


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    cfg003 = read_json(EXP003 / "config.json")
    cohorts = read_json(EXP003 / "cohorts.json")
    setup_deterministic(cfg003["seed"] + 404)

    joint_names = [r["character"] for r in cohorts["joint"]]
    transfer_entries = cohorts["transfer"]
    transfer_names = [r["character"] for r in transfer_entries]

    # Load 003 checkpoints (read-only)
    jd = load_file(str(EXP003 / "checkpoints/joint_dense.safetensors"))
    td = load_file(str(EXP003 / "checkpoints/transfer_dense.safetensors"))
    js = load_file(str(EXP003 / "checkpoints/joint_sparse.safetensors"))
    ts = load_file(str(EXP003 / "checkpoints/transfer_sparse.safetensors"))

    sae, W_dense, z_nnomp_joint, z_nnomp_trans, sae_info = rebuild_posthoc_sae_from_003(cfg003, jd, td)
    z_e2e_joint = js["z"].cuda()
    z_e2e_trans = ts["z"].cuda()

    # Build decoders for both systems
    mcfg = cfg003["model"]
    e2e_bank = SparseDictionaryBank(
        len(transfer_names),
        tokens=mcfg["tokens"],
        features=mcfg["features"],
        k=mcfg["k"],
        speaker_dim=mcfg["speaker_dim"],
        bottleneck_dim=mcfg["code_dim"],
        use_bias=mcfg["use_bias"],
        frozen_dict=js["dictionary"],
        frozen_proj=js["proj"],
    ).cuda().eval()

    def decode_e2e(z_vec: torch.Tensor) -> torch.Tensor:
        return e2e_bank.decode_sparse(z_vec[None])[0]

    def decode_nnomp(z_vec: torch.Tensor) -> torch.Tensor:
        c = sae.decode(z_vec[None])
        return torch.einsum("br,trd->btd", c, W_dense)[0]

    # Step 1: Acoustic probing on the 80 joint characters
    print("Extracting acoustics for 80 joint characters...", flush=True)
    ac_map = compute_joint_acoustics(joint_names)
    ac_list = [ac_map[c] for c in joint_names]

    probe_e2e = probe_features(z_e2e_joint.cpu().numpy(), ac_list, min_active=6)
    probe_nnomp = probe_features(z_nnomp_joint.cpu().numpy(), ac_list, min_active=6)

    print("\n=== ACOUSTIC PROBING SUMMARY (80 joint chars) ===")
    for attr in ("log_f0", "centroid_hz", "flatness", "f0_iqr_hz"):
        print(
            f"  {attr:12s} | e2e max|r|={probe_e2e[attr]['max_abs_pearson']:.3f} (strong={probe_e2e[attr]['n_strong_r_ge_0_35']:2d}) | "
            f"nnomp max|r|={probe_nnomp[attr]['max_abs_pearson']:.3f} (strong={probe_nnomp[attr]['n_strong_r_ge_0_35']:2d})",
            flush=True,
        )

    # Step 2: Causal Steering Benchmark on 4 diverse unseen transfer anchors
    anchor_chars = [
        "arknights:arknights:agoat",   # high_female
        "genshin:genshin:Emilie",      # mid_high
        "arknights:arknights:stward",  # mid_low (young male)
        "arknights:arknights:totter",  # low_male (deep male)
    ]
    anchor_indices = [transfer_names.index(c) for c in anchor_chars]

    transfer_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, transfer_names, cache_mib=256)
    teacher, tokenizer = load_frozen_teacher(transfer_ds, precision=cfg003["training"]["precision"], device="cuda")
    codec = load_frozen_codec(transfer_ds, device="cuda")

    text = cfg003["synthesis"]["text"]
    seed = cfg003["synthesis"]["seed"]
    scales = (0.0, 1.0, 2.0, 3.0)

    systems = {
        "e2e_sparse_k32": {
            "probe": probe_e2e,
            "z_trans": z_e2e_trans,
            "decode": decode_e2e,
        },
        "posthoc_sae_nnomp_k32": {
            "probe": probe_nnomp,
            "z_trans": z_nnomp_trans,
            "decode": decode_nnomp,
        },
    }

    # Test 4 steering axes: F0 up, F0 down, Brightness up, Brightness down
    axes = [
        ("f0_up", "log_f0", "top_positive", "f0_median_hz", +1),
        ("f0_down", "log_f0", "top_negative", "f0_median_hz", -1),
        ("bright_up", "centroid_hz", "top_positive", "spectral_centroid_hz", +1),
        ("bright_down", "centroid_hz", "top_negative", "spectral_centroid_hz", -1),
    ]

    steering_results = {}
    for sys_name, sys_info in systems.items():
        probe = sys_info["probe"]
        z_trans = sys_info["z_trans"]
        decode_fn = sys_info["decode"]
        sys_out = {"axes": {}}
        print(f"\n=== CAUSAL STEERING: {sys_name} ===", flush=True)

        # First synthesize base voices for the 4 anchors (and lock fixed_frames per anchor)
        base_info = {}
        for idx, char in zip(anchor_indices, anchor_chars):
            slug = char.split(":")[-1]
            wav, sr, frames = synthesize_from_tokens(
                teacher, tokenizer, codec, decode_fn(z_trans[idx]), text, seed=seed, steps=32, cfg_scale=3.0
            )
            p = ARTIFACTS / "steering" / sys_name / slug / "base.wav"
            save_wav(p, wav, sr)
            base_info[char] = {"frames": frames, "wav": str(p), "acoustics": acoustic_summary(wav, sr)}

        for axis_name, attr, polarity, target_key, expected_sign in axes:
            top_list = probe[attr][polarity]
            if not top_list:
                continue
            feat_meta = top_list[0]
            f_idx = feat_meta["feature"]
            unit_strength = feat_meta["pos_mean"]

            axis_cases = []
            monotone_scores = []
            deltas_at_2x = []
            for idx, char in zip(anchor_indices, anchor_chars):
                slug = char.split(":")[-1]
                sweep = []
                vals = []
                for sc in scales:
                    z_mod = z_trans[idx].clone()
                    if sc == 0.0:
                        # Exact base voice without adding feature
                        z_mod[f_idx] = 0.0
                    else:
                        z_mod[f_idx] = z_mod[f_idx] + sc * unit_strength
                    wav, sr, _ = synthesize_from_tokens(
                        teacher,
                        tokenizer,
                        codec,
                        decode_fn(z_mod),
                        text,
                        seed=seed,
                        steps=32,
                        cfg_scale=3.0,
                        fixed_frames=base_info[char]["frames"],
                    )
                    out_wav = ARTIFACTS / "steering" / sys_name / slug / f"{axis_name}_s{sc:.1f}.wav"
                    save_wav(out_wav, wav, sr)
                    ac = acoustic_summary(wav, sr)
                    sweep.append({"scale": sc, "wav": str(out_wav), "acoustics": ac})
                    vals.append(ac[target_key])

                # Compute signed monotonicity & 0 -> 2x delta
                if all(v is not None and math.isfinite(v) for v in vals):
                    rho, _ = spearmanr(scales, vals)
                    signed_rho = float(rho * expected_sign) if np.isfinite(rho) else 0.0
                    if target_key == "f0_median_hz":
                        delta_2x = float(12.0 * np.log2(vals[2] / vals[0]) * expected_sign)
                        delta_3x = float(12.0 * np.log2(vals[3] / vals[0]) * expected_sign)
                    else:
                        delta_2x = float((vals[2] - vals[0]) * expected_sign)
                        delta_3x = float((vals[3] - vals[0]) * expected_sign)
                    monotone_scores.append(signed_rho)
                    deltas_at_2x.append(delta_2x)
                else:
                    signed_rho, delta_2x, delta_3x = None, None, None

                axis_cases.append(
                    {
                        "character": char,
                        "base_wav": base_info[char]["wav"],
                        "signed_spearman": round(signed_rho, 4) if signed_rho is not None else None,
                        "expected_dir_delta_2x": round(delta_2x, 2) if delta_2x is not None else None,
                        "expected_dir_delta_3x": round(delta_3x, 2) if delta_3x is not None else None,
                        "sweep": sweep,
                    }
                )

            mean_rho = round(float(np.mean(monotone_scores)), 4) if monotone_scores else None
            mean_d2 = round(float(np.mean(deltas_at_2x)), 2) if deltas_at_2x else None
            sys_out["axes"][axis_name] = {
                "selected_feature": feat_meta,
                "unit_strength": unit_strength,
                "mean_signed_spearman": mean_rho,
                "mean_expected_dir_delta_2x": mean_d2,
                "unit": "semitones" if target_key == "f0_median_hz" else "Hz",
                "cases": axis_cases,
            }
            print(
                f"  [{axis_name:11s}] feat=#{f_idx:3d} (joint r={feat_meta['pearson_r']:+.3f}, n={feat_meta['active_chars']:2d}) | "
                f"causal signed_rho={mean_rho} | mean delta@2x={mean_d2:+.2f} {'st' if target_key=='f0_median_hz' else 'Hz'}",
                flush=True,
            )

        steering_results[sys_name] = sys_out

    report = {
        "source_experiment": "003_e2e_sparse_balanced",
        "anchors": anchor_chars,
        "scales": list(scales),
        "probing": {
            "e2e_sparse_k32": probe_e2e,
            "posthoc_sae_nnomp_k32": probe_nnomp,
        },
        "causal_steering": steering_results,
    }
    atomic_json(ROOT / "results.json", report)
    print("\nSaved steering benchmark to", ROOT / "results.json", flush=True)


if __name__ == "__main__":
    main()
