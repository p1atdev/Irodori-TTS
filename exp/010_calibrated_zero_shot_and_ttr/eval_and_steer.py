"""Evaluate exp/010 Calibrated Zero-Shot Encoder + Fast Monotonic Probe-TVD v2 on ALL 116 val chars + 4-axis/2D steering."""

from __future__ import annotations

import math
import re
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.stats import pearsonr
from torch.nn import functional as F

from exp.lib.data import SpeakerDataset, evaluate_bank, load_frozen_codec, load_frozen_teacher
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, setup_deterministic
from exp.lib.steering_eval import (
    CONCEPT_NAMES,
    DEFAULT_STEERING_SEEDS,
    DEFAULT_STEERING_TEXTS,
    apply_bipolar_delta,
    evaluate_bipolar_axis,
    extract_voiced_acoustics,
    speech_health,
    transform_orthogonal_concepts,
)
from exp.lib.synthesis import acoustic_summary, save_wav, synthesize_from_tokens
from exp.lib.zero_shot import FrozenPaletteDecoder, PackedRefCache, PaletteZeroShotEncoder, ProbeTVDRefiner

ROOT = Path(__file__).resolve().parent
EXP008 = ROOT.parent / "008_fullscale_disentangled_dictionary"
EXP009 = ROOT.parent / "009_zero_shot_encoder_and_distillation"
CKPT = ROOT / "checkpoints"
ARTIFACTS = ROOT / "artifacts"

CONDITIONS = ("native_1clip", "zs_1clip_k8", "zs_1clip_k32", "zs_ttr14_1clip_k32")


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\u3040-\u30ff\u4e00-\u9fff]+", "_", name).strip("_")[:60]


def evaluate_compositional_2d_multi(
    *,
    teacher,
    tokenizer,
    codec,
    decode_fn,
    anchor_name: str,
    z_base: torch.Tensor,
    axis_a: tuple[str, int, int, float, int],
    axis_b: tuple[str, int, int, float, int],
    concept_fit: dict,
    out_dir: Path,
    grid: tuple[float, ...] = (-1.5, 0.0, 1.5),
    texts: tuple[str, ...] = DEFAULT_STEERING_TEXTS,
    seeds: tuple[int, ...] = DEFAULT_STEERING_SEEDS,
) -> dict:
    name_a, pos_a, neg_a, step_a, idx_a = axis_a
    name_b, pos_b, neg_b, step_b, idx_b = axis_b
    slug = anchor_name.split(":")[-1]

    base_map: dict[tuple[int, int], tuple[np.ndarray, int, int]] = {}
    for t_i, txt in enumerate(texts):
        for s in seeds:
            base_map[(t_i, s)] = synthesize_from_tokens(
                teacher, tokenizer, codec, decode_fn(z_base), txt, seed=s, steps=32, cfg_scale=3.0
            )

    cells = []
    for aa in grid:
        for ab in grid:
            log_f0s, val_as, val_bs, vrs = [], [], [], []
            rep_wav = None
            for t_i, txt in enumerate(texts):
                for s in seeds:
                    if aa == 0.0 and ab == 0.0:
                        wav, sr, _ = base_map[(t_i, s)]
                    else:
                        _, _, fixed_frames = base_map[(t_i, s)]
                        z_mod = apply_bipolar_delta(z_base, pos_a, neg_a, aa * step_a)
                        z_mod = apply_bipolar_delta(z_mod, pos_b, neg_b, ab * step_b)
                        wav, sr, _ = synthesize_from_tokens(
                            teacher,
                            tokenizer,
                            codec,
                            decode_fn(z_mod),
                            txt,
                            seed=s,
                            steps=32,
                            cfg_scale=3.0,
                            fixed_frames=fixed_frames,
                        )
                    p = out_dir / slug / f"{name_a}{aa:+.1f}_{name_b}{ab:+.1f}_t{t_i}_s{s}.wav"
                    save_wav(p, wav, sr)
                    if t_i == 0 and s == seeds[0]:
                        rep_wav = str(p)
                    va = extract_voiced_acoustics(wav, sr)
                    hl = speech_health(wav, sr)
                    _, _, orth_raw = transform_orthogonal_concepts([va], concept_fit)
                    orth = orth_raw[0]
                    if math.isfinite(va["log_f0"]):
                        log_f0s.append(va["log_f0"])
                    if math.isfinite(orth[idx_a]):
                        val_as.append(float(orth[idx_a]))
                    if math.isfinite(orth[idx_b]):
                        val_bs.append(float(orth[idx_b]))
                    vrs.append(hl["voiced_ratio"])
            geom_f0 = float(2.0 ** np.mean(log_f0s)) if log_f0s else None
            cells.append(
                {
                    "alpha_a": aa,
                    "alpha_b": ab,
                    "wav": rep_wav,
                    "geom_f0_hz": round(geom_f0, 2) if geom_f0 is not None else None,
                    "val_a": round(float(np.mean(val_as)), 4) if val_as else None,
                    "val_b": round(float(np.mean(val_bs)), 2) if val_bs else None,
                    "voiced_ratio": round(float(np.mean(vrs)), 3),
                }
            )
    return {"anchor": anchor_name, "axis_a": name_a, "axis_b": name_b, "grid": list(grid), "cells": cells}


def main() -> None:
    cfg = read_json(ROOT / "config.json")
    cohorts = read_json(EXP008 / "cohorts.json")
    cstats = read_json(EXP008 / "concept_stats.json")
    syn009 = read_json(EXP009 / "synthesis_eval.json")
    setup_deterministic(cfg["seed"] + 1010)

    val_entries = cohorts["validation"]
    val_names = [e["character"] for e in val_entries]
    val32_set = set(cohorts["exp007_val32"])
    val32_indices = [val_names.index(c) for c in cohorts["exp007_val32"]]

    cache_dir = Path(cfg["ssd_cache_dir"])
    val_cache = PackedRefCache(cache_dir / "val116_refs.pt")
    assert val_cache.char_names == val_names

    j008 = load_file(str(EXP008 / "checkpoints/joint_fullscale.safetensors"))
    decoder = FrozenPaletteDecoder(
        dictionary=j008["dictionary"],
        proj=j008["proj"],
        effective_bias=j008["effective_bias"],
        macro_features=64,
        k_macro=8,
        k_fine=24,
        num_bipolar_pairs=4,
        target_rms=0.75,
        rms_headroom=0.25,
    ).cuda().eval()

    encoder = PaletteZeroShotEncoder(**cfg["encoder"]).cuda().eval()
    encoder.load_state_dict(load_file(str(CKPT / "zs_encoder_best.safetensors")))

    val_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, val_names, cache_mib=128)
    teacher, tokenizer = load_frozen_teacher(val_ds, precision="bf16", device="cuda")
    codec = load_frozen_codec(val_ds, device="cuda")

    # 1. Zero-Shot 1-Clip Inference + Multi-Clip Consistency
    print("\n=== 1-CLIP CALIBRATED ZERO-SHOT INFERENCE (ALL 116 VAL CHARS) ===", flush=True)
    ref_s_all, ref_m_all, a_ref_all = val_cache.collate_clips(val_cache.primary_clip, device="cuda", augment=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        u_m_all, u_f_all, _, _, s_b_all = encoder(ref_s_all, ref_m_all, a_ref_all, decoder, return_bipolar_s=True)
        zs_tok_c, zs_tok_f, zs_z_full = decoder.decode_logits(u_m_all, u_f_all, ste=False)
        bip_tau = F.softplus(encoder.bipolar_eta).detach()
    torch.cuda.synchronize()
    zs_ms_per_char = (time.perf_counter() - t0) * 1000.0 / len(val_names)

    clip_cons_z, clip_cons_tok = [], []
    with torch.no_grad():
        for ci in val32_indices:
            cands = sorted(val_cache.clips_by_char[ci], key=lambda k: abs(float(val_cache.durations[k]) - 5.0))[:3]
            if len(cands) < 2:
                continue
            rs_c, rm_c, ar_c = val_cache.collate_clips(cands, device="cuda", augment=False)
            um_c, uf_c, _, _ = encoder(rs_c, rm_c, ar_c, decoder)
            _, tf_c, zf_c = decoder.decode_logits(um_c, uf_c, ste=False)
            zf_fine = F.normalize(zf_c[:, 64:], dim=-1)
            tf_flat = F.normalize(tf_c.flatten(1), dim=-1)
            for i in range(len(cands)):
                for j in range(i + 1, len(cands)):
                    clip_cons_z.append(float((zf_fine[i] * zf_fine[j]).sum().item()))
                    clip_cons_tok.append(float((tf_flat[i] * tf_flat[j]).sum().item()))

    # 2. Fast Monotonic Probe-TVD v2 TTR14 on ALL 116 val chars
    print("\n=== 1-CLIP PROBE-TVD v2 TTR14 (ALL 116 VAL CHARS, TRANSCRIPT-FREE) ===", flush=True)
    ttr_cfg = cfg["ttr"]
    refiner = ProbeTVDRefiner(
        teacher,
        tokenizer,
        decoder,
        rollout_steps=ttr_cfg["rollout_steps"],
        timesteps=tuple(ttr_cfg["timesteps"]),
        seed=cfg["seed"] + 55,
    )
    # Warm up 1 dummy pass
    _ = refiner.refine_v2(
        val_cache.get_clip_state(val_cache.primary_clip[0]),
        a_ref_all[0],
        u_m_all[0],
        u_f_all[0],
        s_bipolar_0=s_b_all[0],
        bipolar_tau=bip_tau,
        steps=2,
        adapt_steps=1,
        cfg_scale=ttr_cfg["cfg_scale"],
    )

    ttr_z_list, ttr_tc_list, ttr_tf_list, ttr_times, best_steps, keep_fine_counts = [], [], [], [], [], []
    for idx in range(len(val_names)):
        clip_i = val_cache.primary_clip[idx]
        res = refiner.refine_v2(
            val_cache.get_clip_state(clip_i),
            a_ref_all[idx],
            u_m_all[idx],
            u_f_all[idx],
            s_bipolar_0=s_b_all[idx],
            bipolar_tau=bip_tau,
            steps=ttr_cfg["steps"],
            adapt_steps=ttr_cfg["adapt_steps"],
            lr=ttr_cfg["lr"],
            bipolar_lr_scale=ttr_cfg["bipolar_lr_scale"],
            cfg_scale=ttr_cfg["cfg_scale"],
            fine_candidate_k=ttr_cfg["fine_candidate_k"],
            fine_candidate_scale=ttr_cfg["fine_candidate_scale"],
            macro_candidate_k=ttr_cfg["macro_candidate_k"],
            macro_candidate_scale=ttr_cfg["macro_candidate_scale"],
            trust_weight=ttr_cfg["trust_weight"],
            norm_floor_weight=ttr_cfg["norm_floor_weight"],
        )
        ttr_z_list.append(res["z_full"])
        ttr_tc_list.append(res["tokens_coarse"])
        ttr_tf_list.append(res["tokens_full"])
        ttr_times.append(res["elapsed_ms"])
        best_steps.append(int(res["best_step"]))
        keep_f = int(((zs_z_full[idx, 64:] > 0) & (res["z_full"][64:] > 0)).sum().item())
        keep_fine_counts.append(keep_f)
        if (idx + 1) % 20 == 0 or idx + 1 == len(val_names):
            print(
                f"TTR14 refined {idx + 1}/{len(val_names)} chars "
                f"(mean {np.mean(ttr_times):.1f} ms/char, keep_f={np.mean(keep_fine_counts):.1f}/24)...",
                flush=True,
            )

    ttr_z_full = torch.stack(ttr_z_list, dim=0)
    ttr_tok_c = torch.stack(ttr_tc_list, dim=0)
    ttr_tok_f = torch.stack(ttr_tf_list, dim=0)

    save_file(
        {
            "zs_z_full": zs_z_full.detach().cpu(),
            "zs_tok_c": zs_tok_c.detach().cpu(),
            "zs_tok_f": zs_tok_f.detach().cpu(),
            "ttr_z_full": ttr_z_full.detach().cpu(),
            "ttr_tok_c": ttr_tok_c.detach().cpu(),
            "ttr_tok_f": ttr_tok_f.detach().cpu(),
        },
        str(CKPT / "val116_inferred_1clip.safetensors"),
    )

    def probe_inferred(z_mat: torch.Tensor) -> dict:
        zn = z_mat.detach().cpu().numpy()
        an = a_ref_all.detach().cpu().numpy()
        valid = an[:, 4] > 0.5
        coact = sum(int(((zn[:, 2 * p] > 0) & (zn[:, 2 * p + 1] > 0)).sum()) for p in range(4))
        df = torch.einsum("br,trd->btd", z_mat[:, 64:].float() @ decoder.d_fine, decoder.proj).flatten(1)
        corrs = {}
        for a_i, cname in enumerate(CONCEPT_NAMES):
            s = zn[valid, 2 * a_i] - zn[valid, 2 * a_i + 1]
            corrs[cname] = round(float(pearsonr(s, an[valid, a_i])[0]) if s.std() > 1e-8 else 0.0, 4)
        return {
            "bipolar_r_vs_ref_clip": corrs,
            "opposite_pole_coactivations": coact,
            "mean_delta_fine_norm": round(float(df.norm(dim=-1).mean().item()), 2),
        }

    fm_summary = {}
    for label, idxs in (("all116", None), ("val32_matched007", val32_indices)):
        fm_summary[label] = {}
        for cname, toks in (
            ("zs_1clip_k8", zs_tok_c),
            ("zs_1clip_k32", zs_tok_f),
            ("zs_ttr14_1clip_k32", ttr_tok_f),
        ):
            m = evaluate_bank(
                teacher,
                val_ds,
                toks,
                split="test",
                eval_batch_size=8,
                eval_timesteps=(0.15, 0.35, 0.65, 0.85),
                duration_weight=0.1,
                duration_huber_delta=0.1,
                seed=cfg["seed"] + 999,
                strip_caption=True,
                char_indices=idxs,
            )
            fm_summary[label][cname] = m
            print(f"[TEST FM {label:16s}] {cname:20s}: fm={m['fm_mse']:.4f}, dur={m['duration_frames_mae']:.2f}", flush=True)

    # 3. Synthesize ALL 116 val chars (reusing exact native_1clip wav & duration from exp/009 for exact apples-to-apples!)
    syn009_by_char = {c["character"]: c for c in syn009["cases"]}
    gallery_116 = read_json(EXP008 / "artifacts/val116_gallery.json")
    syn_cfg = cfg["synthesis"]
    cases = []
    agg_cat_f0: dict[str, list[float]] = {c: [] for c in CONDITIONS}
    agg_ref_f0: dict[str, list[float]] = {c: [] for c in CONDITIONS}
    agg_cat_f0_32: dict[str, list[float]] = {c: [] for c in CONDITIONS}

    print("\n=== SYNTHESIZING ALL 116 VAL CHARS x 3 NEW CONDITIONS (REUSING EXACT native_1clip) ===", flush=True)
    for idx, entry in enumerate(val_entries):
        char = entry["character"]
        slug = f"{idx:03d}_{entry['f0_band']}_{slugify(char)}"
        out_dir = ARTIFACTS / "listening" / slug
        out_dir.mkdir(parents=True, exist_ok=True)
        gt_paths = gallery_116[char]
        clip_i = val_cache.primary_clip[idx]
        ref_clip_f0 = float(val_cache.clip_f0_hz[clip_i])

        # Exact native_1clip from exp/009 + locked frame count
        nat_rep = syn009_by_char[char]["conditions"]["native_1clip"]
        rate = codec.sample_rate / codec.model.hop_length
        fixed_frames = round(nat_rep["acoustics"]["duration_s"] * rate)

        cond_rep = {"native_1clip": nat_rep}
        for cond, st_cat, st_ref in (("native_1clip", nat_rep["f0_err_catalog_st"], nat_rep["f0_err_refclip_st"]),):
            if st_cat is not None:
                agg_cat_f0[cond].append(float(st_cat))
                if char in val32_set:
                    agg_cat_f0_32[cond].append(float(st_cat))
            if st_ref is not None:
                agg_ref_f0[cond].append(float(st_ref))

        tok_map = {
            "zs_1clip_k8": zs_tok_c[idx],
            "zs_1clip_k32": zs_tok_f[idx],
            "zs_ttr14_1clip_k32": ttr_tok_f[idx],
        }
        for cond in ("zs_1clip_k8", "zs_1clip_k32", "zs_ttr14_1clip_k32"):
            wav, sr, _ = synthesize_from_tokens(
                teacher,
                tokenizer,
                codec,
                tok_map[cond],
                syn_cfg["text"],
                seed=syn_cfg["seed"],
                steps=syn_cfg["steps"],
                cfg_scale=syn_cfg["cfg_scale"],
                max_seconds=syn_cfg["max_seconds"],
                fixed_frames=fixed_frames,
            )
            p = out_dir / f"{cond}.wav"
            save_wav(p, wav, sr)
            ac = acoustic_summary(wav, sr)
            st_cat = (
                abs(12.0 * np.log2(ac["f0_median_hz"] / entry["f0_median_hz"]))
                if ac["f0_median_hz"] is not None
                else None
            )
            st_ref = (
                abs(12.0 * np.log2(ac["f0_median_hz"] / ref_clip_f0))
                if (ac["f0_median_hz"] is not None and math.isfinite(ref_clip_f0) and ref_clip_f0 > 0)
                else None
            )
            if st_cat is not None:
                agg_cat_f0[cond].append(float(st_cat))
                if char in val32_set:
                    agg_cat_f0_32[cond].append(float(st_cat))
            if st_ref is not None:
                agg_ref_f0[cond].append(float(st_ref))
            cond_rep[cond] = {
                "wav": str(p),
                "f0_err_catalog_st": round(float(st_cat), 2) if st_cat is not None else None,
                "f0_err_refclip_st": round(float(st_ref), 2) if st_ref is not None else None,
                "acoustics": ac,
            }
        cases.append(
            {
                "index": idx,
                "character": char,
                "in_exp007_val32": char in val32_set,
                "f0_band": entry["f0_band"],
                "catalog_f0_hz": entry["f0_median_hz"],
                "ref_clip_f0_hz": round(ref_clip_f0, 2) if math.isfinite(ref_clip_f0) else None,
                "slug": slug,
                "gt_wav": gt_paths[0],
                "gt_wavs": gt_paths,
                "conditions": cond_rep,
            }
        )
        if (idx + 1) % 20 == 0 or idx + 1 == len(val_entries):
            print(f"Synthesized {idx + 1}/{len(val_entries)} chars...", flush=True)

    syn_summary = {
        "evaluated_characters": len(cases),
        "mean_scores": {
            c: {
                "mean_f0_err_catalog_st": round(float(np.mean(agg_cat_f0[c])), 3),
                "median_f0_err_catalog_st": round(float(np.median(agg_cat_f0[c])), 3),
                "mean_f0_err_refclip_st": round(float(np.mean(agg_ref_f0[c])), 3),
                "median_f0_err_refclip_st": round(float(np.median(agg_ref_f0[c])), 3),
                "val32_mean_f0_err_catalog_st": round(float(np.mean(agg_cat_f0_32[c])), 3),
            }
            for c in CONDITIONS
        },
        "cases": cases,
    }
    atomic_json(ROOT / "synthesis_eval.json", syn_summary)
    print("116-char F0 summary:", syn_summary["mean_scores"], flush=True)

    # 4. 1-Clip Direct 4-Axis Bipolar Steering (BOTH zs_1clip & zs_ttr14_1clip) + 2D Pitch x Brightness
    anchor_chars = [
        "arknights:arknights:agoat",
        "genshin:genshin:Emilie",
        "arknights:arknights:stward",
        "arknights:arknights:totter",
    ]
    anchor_idx = [val_names.index(c) for c in anchor_chars]
    z_joint_008 = j008["z_full"]

    def bipolar_unit_step(pair_idx: int) -> float:
        s = z_joint_008[:, 2 * pair_idx] - z_joint_008[:, 2 * pair_idx + 1]
        return float(max(0.28, min(0.55, 0.85 * float(s.std().item()))))

    axes_spec = [
        ("pitch", 0, 1, 0),
        ("voiced_brightness", 2, 3, 1),
        ("voiced_breathiness", 4, 5, 2),
        ("pitch_expressiveness", 6, 7, 3),
    ]
    axis_steps = {name: bipolar_unit_step(ti) for name, _, _, ti in axes_spec}

    steering_systems = {}
    for sys_name, z_src in (("zs_1clip", zs_z_full), ("zs_ttr14_1clip", ttr_z_full)):
        print(f"\n=== 1-CLIP DIRECT 4-AXIS BIPOLAR STEERING ({sys_name}) ===", flush=True)
        sys_axes = {}
        for axis_name, pos_i, neg_i, target_i in axes_spec:
            u_step = axis_steps[axis_name]
            res = evaluate_bipolar_axis(
                teacher=teacher,
                tokenizer=tokenizer,
                codec=codec,
                decode_fn=lambda zv: decoder.decode_sparse(zv[None])[0],
                anchor_names=anchor_chars,
                anchor_z=z_src[anchor_idx],
                pos_idx=pos_i,
                neg_idx=neg_i,
                unit_step=u_step,
                target_axis_idx=target_i,
                concept_fit=cstats,
                out_dir=ARTIFACTS / "steering" / sys_name,
                axis_name=axis_name,
            )
            sys_axes[axis_name] = res
            print(
                f"  [{sys_name:14s} | {axis_name:20s}] rho={res['mean_spearman_full']} | "
                f"span={res['mean_span_neg2_to_pos2']:+.2f} {res['unit']} | 1x={res['mean_abs_shift_1x']}",
                flush=True,
            )
        steering_systems[sys_name] = {"axes": sys_axes}

    print("\n=== 1-CLIP TTR14 2D COMPOSITIONAL STEERING ===", flush=True)
    comp_2d = []
    for a_char in ("genshin:genshin:Emilie", "arknights:arknights:stward"):
        ci = val_names.index(a_char)
        res2d = evaluate_compositional_2d_multi(
            teacher=teacher,
            tokenizer=tokenizer,
            codec=codec,
            decode_fn=lambda zv: decoder.decode_sparse(zv[None])[0],
            anchor_name=a_char,
            z_base=ttr_z_full[ci],
            axis_a=("pitch", 0, 1, axis_steps["pitch"], 0),
            axis_b=("bright", 2, 3, axis_steps["voiced_brightness"], 1),
            concept_fit=cstats,
            out_dir=ARTIFACTS / "steering_2d" / "pitch_x_brightness",
        )
        comp_2d.append(res2d)
        print(f"  Completed 2D pitch_x_brightness on {a_char}", flush=True)

    atomic_json(
        ROOT / "steering_eval.json",
        {
            "anchors": anchor_chars,
            "systems": steering_systems,
            "compositional_2d": {"pitch_x_brightness": comp_2d},
        },
    )
    atomic_json(
        ROOT / "eval_summary.json",
        {
            "latency_ms_per_char": {
                "zs_1clip_batched_mean": round(zs_ms_per_char, 2),
                "ttr14_mean": round(float(np.mean(ttr_times)), 1),
                "ttr14_p50": round(float(np.median(ttr_times)), 1),
                "ttr14_p95": round(float(np.percentile(ttr_times, 95)), 1),
            },
            "ttr14_diagnostics": {
                "mean_keep_fine_of_24": round(float(np.mean(keep_fine_counts)), 2),
                "mean_best_step": round(float(np.mean(best_steps)), 2),
                "step0_fallback_count": int(sum(s == 0 for s in best_steps)),
            },
            "val32_multiclip_consistency": {
                "z_fine_cosine_mean": round(float(np.mean(clip_cons_z)), 4),
                "tokens_full_cosine_mean": round(float(np.mean(clip_cons_tok)), 4),
            },
            "probing_1clip": {
                "zs_1clip": probe_inferred(zs_z_full),
                "zs_ttr14_1clip": probe_inferred(ttr_z_full),
            },
            "heldout_test_fm": fm_summary,
        },
    )
    print("\nSaved exp/010 eval_summary.json & steering_eval.json", flush=True)


if __name__ == "__main__":
    main()
