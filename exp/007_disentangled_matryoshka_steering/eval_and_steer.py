"""Synthesize 32 unseen transfer chars + build 116-char validation gallery + run bug-free multi-text/seed steering."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file

from exp.lib.data import SpeakerDataset, load_frozen_codec, load_frozen_teacher
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, read_jsonl, setup_deterministic
from exp.lib.sparse import DisentangledMatryoshkaBank, MatryoshkaSparseDictionaryBank
from exp.lib.steering_eval import evaluate_steering_axis
from exp.lib.synthesis import acoustic_summary, save_wav, synthesize_from_tokens

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "checkpoints"
ARTIFACTS = ROOT / "artifacts"

CONDITIONS = ("baseline_k8", "baseline_k32", "proposed_k8", "proposed_k32")


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\u3040-\u30ff\u4e00-\u9fff]+", "_", name).strip("_")[:60]


def main() -> None:
    cfg = read_json(ROOT / "config.json")
    cohorts = read_json(ROOT / "cohorts.json")
    results = read_json(ROOT / "results.json")
    cstats = read_json(ROOT / "concept_stats.json")
    setup_deterministic(cfg["seed"] + 707)

    transfer_entries = cohorts["transfer"]
    transfer_names = [e["character"] for e in transfer_entries]

    # Collect held-out test clips for ALL 116 validation characters to form full 116-char ECAPA gallery!
    by_val_char_test: dict[str, list[dict]] = defaultdict(list)
    for row in read_jsonl(DEFAULT_DATASET_ROOT / "manifest.jsonl"):
        if row["sae_split"] == "validation" and row["utterance_split"] == "test":
            by_val_char_test[row["character_group"]].append(row)

    extra_gallery = {}
    for char, rows in sorted(by_val_char_test.items()):
        picked = sorted(rows, key=lambda r: abs(r["duration_seconds"] - 5.0))[:3]
        extra_gallery[char] = [str(DEFAULT_DATASET_ROOT / r["audio_path"]) for r in picked]
    atomic_json(ARTIFACTS / "val116_gallery.json", extra_gallery)
    print(f"Prepared full validation ECAPA gallery: {len(extra_gallery)} characters", flush=True)

    transfer_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, transfer_names, cache_mib=512)
    teacher, tokenizer = load_frozen_teacher(transfer_ds, precision=cfg["training"]["precision"], device="cuda")
    codec = load_frozen_codec(transfer_ds, device="cuda")

    cond_tokens = load_file(str(CKPT / "transfer_condition_tokens.safetensors"))
    syn_cfg = cfg["synthesis"]

    cases = []
    agg_f0: dict[str, list[float]] = {c: [] for c in CONDITIONS}
    for idx, entry in enumerate(transfer_entries):
        char = entry["character"]
        slug = f"{idx:02d}_{entry['f0_band']}_{slugify(char)}"
        out_dir = ARTIFACTS / "listening" / slug
        out_dir.mkdir(parents=True, exist_ok=True)
        gt_paths = extra_gallery[char]

        fixed_frames = None
        cond_rep = {}
        # Use proposed_k32 first for fixed_frames so all 4 conditions share duration
        for cond in ("proposed_k32", "proposed_k8", "baseline_k32", "baseline_k8"):
            wav, sr, frames = synthesize_from_tokens(
                teacher, tokenizer, codec, cond_tokens[cond][idx], syn_cfg["text"],
                seed=syn_cfg["seed"], steps=syn_cfg["steps"], cfg_scale=syn_cfg["cfg_scale"],
                max_seconds=syn_cfg["max_seconds"], fixed_frames=fixed_frames,
            )
            if fixed_frames is None:
                fixed_frames = frames
            p = out_dir / f"{cond}.wav"
            save_wav(p, wav, sr)
            ac = acoustic_summary(wav, sr)
            st = (
                abs(12.0 * np.log2(ac["f0_median_hz"] / entry["f0_median_hz"]))
                if ac["f0_median_hz"] is not None
                else None
            )
            if st is not None:
                agg_f0[cond].append(float(st))
            cond_rep[cond] = {
                "wav": str(p),
                "f0_err_semitones": round(float(st), 2) if st is not None else None,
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
                "conditions": cond_rep,
            }
        )

    syn_summary = {
        "evaluated_characters": len(cases),
        "mean_scores": {
            c: {
                "mean_f0_err_semitones": round(float(np.mean(agg_f0[c])), 3),
                "median_f0_err_semitones": round(float(np.median(agg_f0[c])), 3),
            }
            for c in CONDITIONS
        },
        "cases": cases,
    }
    atomic_json(ROOT / "synthesis_eval.json", syn_summary)
    print("32-char F0 summary:", syn_summary["mean_scores"], flush=True)

    # --- Bug-free Multi-Text x Multi-Seed Causal Steering Benchmark ---
    mcfg = cfg["model"]
    tb = load_file(str(CKPT / "transfer_baseline.safetensors"))
    tp = load_file(str(CKPT / "transfer_proposed.safetensors"))
    jp = load_file(str(CKPT / "joint_proposed.safetensors"))
    jb = load_file(str(ROOT.parent / "006_matryoshka_e2e_sparse/checkpoints/joint_matryoshka.safetensors"))

    base_bank = MatryoshkaSparseDictionaryBank(
        len(transfer_names), tokens=mcfg["tokens"], features=mcfg["features"], macro_features=mcfg["macro_features"],
        k_macro=mcfg["k_macro"], k_fine=mcfg["k_fine"], speaker_dim=mcfg["speaker_dim"], bottleneck_dim=mcfg["code_dim"],
        use_bias=False, frozen_dict=tb["dictionary"], frozen_proj=tb["proj"],
    ).cuda().eval()
    prop_bank = DisentangledMatryoshkaBank(
        len(transfer_names), anchor_bias=tp["bias"], tokens=mcfg["tokens"], features=mcfg["features"],
        macro_features=mcfg["macro_features"], k_macro=mcfg["k_macro"], k_fine=mcfg["k_fine"],
        speaker_dim=mcfg["speaker_dim"], bottleneck_dim=mcfg["code_dim"], target_rms=mcfg["target_rms"],
        rms_headroom=mcfg["rms_headroom"], frozen_dict=tp["dictionary"], frozen_proj=tp["proj"],
    ).cuda().eval()

    anchor_chars = [
        "arknights:arknights:agoat",
        "genshin:genshin:Emilie",
        "arknights:arknights:stward",
        "arknights:arknights:totter",
    ]
    anchor_idx = [transfer_names.index(c) for c in anchor_chars]

    # Pick features for baseline via joint probing on Macro (0..63), and for proposed directly via guided slots 0..3!
    ols = cstats["f0_centroid_ols"]
    f0_centroid_fit = (ols["slope"], ols["intercept"])

    def pos_mean(z_joint: torch.Tensor, f_idx: int) -> float:
        col = z_joint[:, f_idx]
        pos = col[col > 0]
        return float(pos.mean().item()) if len(pos) > 0 else 0.5

    def pick_best_macro(probe_dict: dict, attr: str, want_pos: bool) -> int:
        cands = probe_dict[attr]["macro_top4"]
        signed = [e for e in cands if (e["pearson_r"] > 0 if want_pos else e["pearson_r"] < 0)]
        return signed[0]["feature"] if signed else cands[0]["feature"]

    probe_b = results["joint_probing"]["baseline"]
    base_feats = {
        "f0_up": (pick_best_macro(probe_b, "log_f0", True), "f0_hz", +1),
        "f0_down": (pick_best_macro(probe_b, "log_f0", False), "f0_hz", -1),
        "res_bright_up": (pick_best_macro(probe_b, "residual_centroid", True), "residual_centroid_hz", +1),
        "res_bright_down": (pick_best_macro(probe_b, "residual_centroid", False), "residual_centroid_hz", -1),
    }
    prop_feats = {
        "f0_up": (0, "f0_hz", +1),
        "f0_down": (1, "f0_hz", -1),
        "res_bright_up": (2, "residual_centroid_hz", +1),
        "res_bright_down": (3, "residual_centroid_hz", -1),
    }

    steering_out = {"anchors": anchor_chars, "f0_centroid_ols": ols, "systems": {}}
    for sys_name, bank, z_j, z_t, feat_map in (
        ("baseline_matryoshka", base_bank, jb["z_full"], tb["z_full"].cuda(), base_feats),
        ("proposed_disentangled", prop_bank, jp["z_full"], tp["z_full"].cuda(), prop_feats),
    ):
        print(f"\n=== BUG-FREE CAUSAL STEERING ({sys_name}) ===", flush=True)
        sys_axes = {}
        for axis_name, (f_idx, metric_key, sign) in feat_map.items():
            u_str = pos_mean(z_j, f_idx)
            res = evaluate_steering_axis(
                teacher=teacher,
                tokenizer=tokenizer,
                codec=codec,
                decode_fn=lambda zv, b=bank: b.decode_sparse(zv[None])[0],
                anchor_names=anchor_chars,
                anchor_z=z_t[anchor_idx],
                feature_idx=f_idx,
                unit_strength=u_str,
                target_metric=metric_key,
                expected_sign=sign,
                f0_centroid_fit=f0_centroid_fit,
                out_dir=ARTIFACTS / "steering" / sys_name,
                axis_name=axis_name,
            )
            sys_axes[axis_name] = res
            print(
                f"  [{axis_name:15s}] feat=#{f_idx:2d} (u={u_str:.3f}) | rho={res['mean_signed_spearman_pos']} | "
                f"d2x={res['mean_expected_dir_delta_2x']:+.2f}{res['unit']} | "
                f"leak_f0={res['mean_abs_f0_shift_2x_st']}st | leak_resC={res['mean_abs_res_centroid_shift_2x_hz']}Hz",
                flush=True,
            )
        steering_out["systems"][sys_name] = {"axes": sys_axes}

    atomic_json(ROOT / "steering_eval.json", steering_out)
    print("\nSaved steering_eval.json", flush=True)


if __name__ == "__main__":
    main()
