"""Synthesize ALL 116 val chars (k8 & k32), run 4-axis Bipolar Steering + 2D Compositional Steering."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from exp.lib.data import SpeakerDataset, load_frozen_codec, load_frozen_teacher
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, read_jsonl, setup_deterministic
from exp.lib.sparse import DisentangledMatryoshkaBank
from exp.lib.steering_eval import (
    CONCEPT_NAMES,
    evaluate_bipolar_axis,
    evaluate_compositional_2d,
)
from exp.lib.synthesis import acoustic_summary, save_wav, synthesize_from_tokens

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "checkpoints"
ARTIFACTS = ROOT / "artifacts"

CONDITIONS = ("fullscale_k8", "fullscale_k32")


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\u3040-\u30ff\u4e00-\u9fff]+", "_", name).strip("_")[:60]


def main() -> None:
    cfg = read_json(ROOT / "config.json")
    cohorts = read_json(ROOT / "cohorts.json")
    cstats = read_json(ROOT / "concept_stats.json")
    setup_deterministic(cfg["seed"] + 808)

    val_entries = cohorts["validation"]
    val_names = [e["character"] for e in val_entries]
    val32_set = set(cohorts["exp007_val32"])

    # Full 116-char validation ECAPA gallery from held-out test utterances
    by_val_char_test: dict[str, list[dict]] = defaultdict(list)
    for row in read_jsonl(DEFAULT_DATASET_ROOT / "manifest.jsonl"):
        if row["sae_split"] == "validation" and row["utterance_split"] == "test":
            by_val_char_test[row["character_group"]].append(row)

    gallery_116 = {}
    for char, rows in sorted(by_val_char_test.items()):
        picked = sorted(rows, key=lambda r: abs(r["duration_seconds"] - 5.0))[:3]
        gallery_116[char] = [str(DEFAULT_DATASET_ROOT / r["audio_path"]) for r in picked]
    atomic_json(ARTIFACTS / "val116_gallery.json", gallery_116)
    print(f"Prepared full 116-char validation gallery.", flush=True)

    val_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, val_names, cache_mib=512)
    teacher, tokenizer = load_frozen_teacher(val_ds, precision=cfg["training"]["precision"], device="cuda")
    codec = load_frozen_codec(val_ds, device="cuda")

    cond_tokens = load_file(str(CKPT / "val116_condition_tokens.safetensors"))
    syn_cfg = cfg["synthesis"]

    cases = []
    agg_f0_116: dict[str, list[float]] = {c: [] for c in CONDITIONS}
    agg_f0_32: dict[str, list[float]] = {c: [] for c in CONDITIONS}
    for idx, entry in enumerate(val_entries):
        char = entry["character"]
        slug = f"{idx:03d}_{entry['f0_band']}_{slugify(char)}"
        out_dir = ARTIFACTS / "listening" / slug
        out_dir.mkdir(parents=True, exist_ok=True)
        gt_paths = gallery_116[char]

        fixed_frames = None
        cond_rep = {}
        for cond in ("fullscale_k32", "fullscale_k8"):
            p = out_dir / f"{cond}.wav"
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
            save_wav(p, wav, sr)
            ac = acoustic_summary(wav, sr)
            st = (
                abs(12.0 * np.log2(ac["f0_median_hz"] / entry["f0_median_hz"]))
                if ac["f0_median_hz"] is not None
                else None
            )
            if st is not None:
                agg_f0_116[cond].append(float(st))
                if char in val32_set:
                    agg_f0_32[cond].append(float(st))
            cond_rep[cond] = {
                "wav": str(p),
                "f0_err_semitones": round(float(st), 2) if st is not None else None,
                "acoustics": ac,
            }
        cases.append(
            {
                "index": idx,
                "character": char,
                "in_exp007_val32": char in val32_set,
                "f0_band": entry["f0_band"],
                "catalog_f0_hz": entry["f0_median_hz"],
                "slug": slug,
                "gt_wav": gt_paths[0],
                "gt_wavs": gt_paths,
                "conditions": cond_rep,
            }
        )
        if (idx + 1) % 20 == 0 or idx + 1 == len(val_entries):
            print(f"Synthesized {idx + 1}/{len(val_entries)} validation characters...", flush=True)

    syn_summary = {
        "evaluated_characters": len(cases),
        "mean_scores": {
            c: {
                "mean_f0_err_semitones": round(float(np.mean(agg_f0_116[c])), 3),
                "median_f0_err_semitones": round(float(np.median(agg_f0_116[c])), 3),
                "val32_mean_f0_err_semitones": round(float(np.mean(agg_f0_32[c])), 3),
            }
            for c in CONDITIONS
        },
        "cases": cases,
    }
    atomic_json(ROOT / "synthesis_eval.json", syn_summary)
    print("116-char F0 summary:", syn_summary["mean_scores"], flush=True)

    # --- 4-Axis Signed Bipolar Pair Steering + 2D Compositional Steering ---
    mcfg = cfg["model"]
    jp = load_file(str(CKPT / "joint_fullscale.safetensors"))
    vp = load_file(str(CKPT / "val116_transfer.safetensors"))

    bank = DisentangledMatryoshkaBank(
        len(val_names),
        anchor_bias=vp["effective_bias"],
        tokens=mcfg["tokens"],
        features=mcfg["features"],
        macro_features=mcfg["macro_features"],
        k_macro=mcfg["k_macro"],
        k_fine=mcfg["k_fine"],
        speaker_dim=mcfg["speaker_dim"],
        bottleneck_dim=mcfg["code_dim"],
        target_rms=mcfg["target_rms"],
        rms_headroom=mcfg["rms_headroom"],
        learnable_delta_bias=False,
        num_bipolar_pairs=mcfg["num_bipolar_pairs"],
        frozen_dict=vp["dictionary"],
        frozen_proj=vp["proj"],
    ).cuda().eval()

    anchor_chars = [
        "arknights:arknights:agoat",
        "genshin:genshin:Emilie",
        "arknights:arknights:stward",
        "arknights:arknights:totter",
    ]
    anchor_idx = [val_names.index(c) for c in anchor_chars]
    z_val = vp["z_full"].cuda()
    z_joint = jp["z_full"]

    # Calibrate symmetric bipolar step from 928-char signed code std (~0.85 std per unit step)
    def bipolar_unit_step(pair_idx: int) -> float:
        s = z_joint[:, 2 * pair_idx] - z_joint[:, 2 * pair_idx + 1]
        sd = float(s.std().item())
        return float(max(0.28, min(0.55, 0.85 * sd)))

    axes_spec = [
        ("pitch", 0, 1, 0),
        ("voiced_brightness", 2, 3, 1),
        ("voiced_breathiness", 4, 5, 2),
        ("pitch_expressiveness", 6, 7, 3),
    ]

    print("\n=== 4-AXIS SIGNED BIPOLAR PAIR STEERING (alpha in -2, -1, 0, +1, +2) ===", flush=True)
    sys_axes = {}
    axis_steps = {}
    for axis_name, pos_i, neg_i, target_i in axes_spec:
        u_step = bipolar_unit_step(target_i)
        axis_steps[axis_name] = u_step
        res = evaluate_bipolar_axis(
            teacher=teacher,
            tokenizer=tokenizer,
            codec=codec,
            decode_fn=lambda zv: bank.decode_sparse(zv[None])[0],
            anchor_names=anchor_chars,
            anchor_z=z_val[anchor_idx],
            pos_idx=pos_i,
            neg_idx=neg_i,
            unit_step=u_step,
            target_axis_idx=target_i,
            concept_fit=cstats,
            out_dir=ARTIFACTS / "steering" / "fullscale_bipolar",
            axis_name=axis_name,
        )
        sys_axes[axis_name] = res
        print(
            f"  [{axis_name:20s}] (#{pos_i}/#{neg_i}, step={u_step:.3f}) | rho={res['mean_spearman_full']} | "
            f"span(-2->+2)={res['mean_span_neg2_to_pos2']:+.2f} {res['unit']} | "
            f"1x_shifts={res['mean_abs_shift_1x']}",
            flush=True,
        )

    # 2D Compositional Steering: Pitch x Brightness & Pitch x Breathiness on Emilie & stward
    print("\n=== 2D COMPOSITIONAL STEERING (3x3 grid) ===", flush=True)
    comp_results = {}
    for comp_name, ax_a, ax_b in (
        (
            "pitch_x_brightness",
            ("pitch", 0, 1, axis_steps["pitch"], 0),
            ("bright", 2, 3, axis_steps["voiced_brightness"], 1),
        ),
        (
            "pitch_x_breathiness",
            ("pitch", 0, 1, axis_steps["pitch"], 0),
            ("breath", 4, 5, axis_steps["voiced_breathiness"], 2),
        ),
    ):
        comp_results[comp_name] = []
        for a_char in ("genshin:genshin:Emilie", "arknights:arknights:stward"):
            ci = val_names.index(a_char)
            res2d = evaluate_compositional_2d(
                teacher=teacher,
                tokenizer=tokenizer,
                codec=codec,
                decode_fn=lambda zv: bank.decode_sparse(zv[None])[0],
                anchor_name=a_char,
                z_base=z_val[ci],
                axis_a=ax_a,
                axis_b=ax_b,
                concept_fit=cstats,
                out_dir=ARTIFACTS / "steering_2d" / comp_name,
            )
            comp_results[comp_name].append(res2d)
            print(f"  Completed 2D {comp_name} on {a_char} (9 clips)", flush=True)

    atomic_json(
        ROOT / "steering_eval.json",
        {
            "anchors": anchor_chars,
            "systems": {"fullscale_bipolar": {"axes": sys_axes}},
            "compositional_2d": comp_results,
        },
    )
    print("\nSaved exp/008 steering_eval.json", flush=True)


if __name__ == "__main__":
    main()
