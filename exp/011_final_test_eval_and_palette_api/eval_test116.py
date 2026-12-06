"""Single-shot locked evaluation on sealed `sae_split == "test"` (116 unseen characters).

Evaluates all 6 locked systems (zero post-unseal tuning):
  1. `native_1clip`: Uncompressed variable-length `S_ref` (non-editable upper bound, locks duration).
  2. `oracle_multiclip_k32`: 240-round multi-clip transfer on frozen `008` dictionary (dictionary ceiling).
  3. `zs_1clip_k8`: ~3 ms Macro-only coarse code.
  4. `zs_1clip_k32`: ~3 ms Fast Mode 1-clip full code.
  5. `zs_ttr_1clip_k32`: ~530 ms Refined Mode 1-clip Probe-TVD v2 (12 steps).
  6. `zs_3clip_k32`: <10 ms 3-clip latent-averaged full code (zero retraining).
Plus deterministic 4-band-stratified 1-clip 4-axis bipolar steering (`zs_1clip`, `zs_ttr_1clip`) and 2D steering.
"""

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

from exp.lib.data import SpeakerDataset, evaluate_bank
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, setup_deterministic
from exp.lib.palette_api import PaletteEngine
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
from exp.lib.zero_shot import PackedRefCache

ROOT = Path(__file__).resolve().parent
EXP008 = ROOT.parent / "008_fullscale_disentangled_dictionary"
EXP010 = ROOT.parent / "010_calibrated_zero_shot_and_ttr"
CKPT = ROOT / "checkpoints"
ARTIFACTS = ROOT / "artifacts"

CONDITIONS = (
    "native_1clip",
    "oracle_multiclip_k32",
    "zs_1clip_k8",
    "zs_1clip_k32",
    "zs_ttr_1clip_k32",
    "zs_3clip_k32",
)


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
    cohorts = read_json(ROOT / "test116_cohorts.json")
    cstats = read_json(EXP008 / "concept_stats.json")
    setup_deterministic(cfg["seed"] + 111)
    CKPT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    test_entries = cohorts["test"]
    test_names = [e["character"] for e in test_entries]
    assert len(test_names) == 116
    non_eroge_idx = [i for i, c in enumerate(test_names) if not c.startswith("eroge_v2:")]
    eroge_idx = [i for i, c in enumerate(test_names) if c.startswith("eroge_v2:")]

    test_cache = PackedRefCache(Path(cfg["ssd_test_cache_dir"]) / "test116_refs.pt")
    assert test_cache.char_names == test_names

    oracle_ckpt = load_file(str(CKPT / "test116_oracle_transfer.safetensors"))
    oracle_tok_f = oracle_ckpt["oracle_k32"].cuda()
    oracle_z_full = oracle_ckpt["z_full"].cuda()

    engine = PaletteEngine.from_checkpoints(device="cuda", precision="bf16", load_codec=True)
    decoder = engine.decoder
    encoder = engine.encoder
    teacher = engine.teacher
    tokenizer = engine.tokenizer
    codec = engine.codec

    test_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, test_names, cache_mib=256)

    # 1. Instant 1-Clip Zero-Shot Inference (Fast Mode) + Single-Speaker & Batched Latency
    print("\n=== [TEST 116] 1-CLIP ZERO-SHOT INFERENCE (FAST MODE) ===", flush=True)
    ref_s_all, ref_m_all, a_ref_all = test_cache.collate_clips(test_cache.primary_clip, device="cuda", augment=False)
    # Warm up encoder
    with torch.no_grad():
        _ = encoder(ref_s_all[:2], ref_m_all[:2], a_ref_all[:2], decoder, return_bipolar_s=True)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        u_m_all, u_f_all, _, _, s_b_all = encoder(ref_s_all, ref_m_all, a_ref_all, decoder, return_bipolar_s=True)
        zs_tok_c, zs_tok_f, zs_z_full = decoder.decode_logits(u_m_all, u_f_all, ste=False)
    torch.cuda.synchronize()
    zs_batched_ms = (time.perf_counter() - t0) * 1000.0 / len(test_names)

    # Single-speaker wall-clock timing (Fast Mode 1-clip & 3-clip)
    zs_single_times: list[float] = []
    zs3_z_list, zs3_tc_list, zs3_tf_list, zs3_times = [], [], [], []
    clip_cons_z, clip_cons_tok = [], []
    for idx in range(len(test_names)):
        c_primary = test_cache.primary_clip[idx]
        vc1 = engine.encode_reference_states(
            [test_cache.get_clip_state(c_primary)], [test_cache.a_ref[c_primary]], mode="fast"
        )
        zs_single_times.append(vc1.elapsed_ms)

        cands3 = sorted(
            test_cache.clips_by_char[idx], key=lambda k: (abs(float(test_cache.durations[k]) - 5.0), k)
        )[:3]
        vc3 = engine.encode_reference_states(
            [test_cache.get_clip_state(k) for k in cands3],
            [test_cache.a_ref[k] for k in cands3],
            mode="fast",
        )
        zs3_z_list.append(vc3.z_full)
        zs3_tc_list.append(vc3.tokens_coarse)
        zs3_tf_list.append(vc3.tokens_full)
        zs3_times.append(vc3.elapsed_ms)

        if len(cands3) >= 2:
            with torch.no_grad():
                rs_c, rm_c, ar_c = test_cache.collate_clips(cands3, device="cuda", augment=False)
                um_c, uf_c, _, _ = encoder(rs_c, rm_c, ar_c, decoder)
                _, tf_c, zf_c = decoder.decode_logits(um_c, uf_c, ste=False)
                zf_fine = F.normalize(zf_c[:, 64:], dim=-1)
                tf_flat = F.normalize(tf_c.flatten(1), dim=-1)
                for i in range(len(cands3)):
                    for j in range(i + 1, len(cands3)):
                        clip_cons_z.append(float((zf_fine[i] * zf_fine[j]).sum().item()))
                        clip_cons_tok.append(float((tf_flat[i] * tf_flat[j]).sum().item()))

    zs3_z_full = torch.stack(zs3_z_list, dim=0)
    zs3_tok_c = torch.stack(zs3_tc_list, dim=0)
    zs3_tok_f = torch.stack(zs3_tf_list, dim=0)
    print(
        f"Fast 1-clip: batched={zs_batched_ms:.2f} ms, single={np.mean(zs_single_times):.2f} ms | "
        f"3-clip avg: {np.mean(zs3_times):.2f} ms",
        flush=True,
    )

    # 2. Refined Mode (Probe-TVD v2, 12 steps, deduplicated Step-0) on ALL 116 test chars
    print("\n=== [TEST 116] 1-CLIP PROBE-TVD v2 (REFINED MODE, TRANSCRIPT-FREE) ===", flush=True)
    # Warm up refiner once
    _ = engine.encode_reference_states(
        [test_cache.get_clip_state(test_cache.primary_clip[0])],
        [test_cache.a_ref[test_cache.primary_clip[0]]],
        mode="refined",
        ttr_steps=2,
    )

    ttr_z_list, ttr_tc_list, ttr_tf_list, ttr_times, best_steps, keep_fine_counts = [], [], [], [], [], []
    for idx in range(len(test_names)):
        clip_i = test_cache.primary_clip[idx]
        vc_ref = engine.encode_reference_states(
            [test_cache.get_clip_state(clip_i)],
            [test_cache.a_ref[clip_i]],
            mode="refined",
        )
        ttr_z_list.append(vc_ref.z_full)
        ttr_tc_list.append(vc_ref.tokens_coarse)
        ttr_tf_list.append(vc_ref.tokens_full)
        ttr_times.append(float(vc_ref.metadata["ttr_ms"]))
        best_steps.append(int(vc_ref.metadata["best_step"]))
        keep_f = int(((zs_z_full[idx, 64:] > 0) & (vc_ref.z_full[64:] > 0)).sum().item())
        keep_fine_counts.append(keep_f)
        if (idx + 1) % 20 == 0 or idx + 1 == len(test_names):
            print(
                f"TTR refined {idx + 1}/{len(test_names)} test chars "
                f"(mean {np.mean(ttr_times):.1f} ms/char, keep_f={np.mean(keep_fine_counts):.1f}/24)...",
                flush=True,
            )

    ttr_z_full = torch.stack(ttr_z_list, dim=0)
    ttr_tok_c = torch.stack(ttr_tc_list, dim=0)
    ttr_tok_f = torch.stack(ttr_tf_list, dim=0)

    save_file(
        {
            "oracle_z_full": oracle_z_full.detach().cpu(),
            "oracle_tok_f": oracle_tok_f.detach().cpu(),
            "zs_z_full": zs_z_full.detach().cpu(),
            "zs_tok_c": zs_tok_c.detach().cpu(),
            "zs_tok_f": zs_tok_f.detach().cpu(),
            "ttr_z_full": ttr_z_full.detach().cpu(),
            "ttr_tok_c": ttr_tok_c.detach().cpu(),
            "ttr_tok_f": ttr_tok_f.detach().cpu(),
            "zs3_z_full": zs3_z_full.detach().cpu(),
            "zs3_tok_c": zs3_tok_c.detach().cpu(),
            "zs3_tok_f": zs3_tok_f.detach().cpu(),
        },
        str(CKPT / "test116_inferred_all.safetensors"),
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

    # 3. Held-out utterance_split == "test" FM MSE & Duration MAE across ALL 5 sparse systems
    print("\n=== [TEST 116] HELD-OUT TEST-UTTERANCE FM MSE & DURATION MAE ===", flush=True)
    fm_summary: dict[str, dict] = {}
    for label, idxs in (("all116", None), ("non_eroge58", non_eroge_idx), ("eroge58", eroge_idx)):
        fm_summary[label] = {}
        for cname, toks in (
            ("oracle_multiclip_k32", oracle_tok_f),
            ("zs_1clip_k8", zs_tok_c),
            ("zs_1clip_k32", zs_tok_f),
            ("zs_ttr_1clip_k32", ttr_tok_f),
            ("zs_3clip_k32", zs3_tok_f),
        ):
            m = evaluate_bank(
                teacher,
                test_ds,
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
            print(f"[TEST FM {label:12s}] {cname:22s}: fm={m['fm_mse']:.4f}, dur={m['duration_frames_mae']:.2f}", flush=True)

    # 4. Synthesize ALL 116 test chars x 6 locked conditions (locked duration from native_1clip)
    gallery_116 = read_json(ARTIFACTS / "test116_gallery.json")
    syn_cfg = cfg["synthesis"]
    cases = []
    agg_cat_f0: dict[str, list[float]] = {c: [] for c in CONDITIONS}
    agg_ref_f0: dict[str, list[float]] = {c: [] for c in CONDITIONS}

    print("\n=== [TEST 116] SYNTHESIZING ALL 116 TEST CHARS x 6 CONDITIONS ===", flush=True)
    for idx, entry in enumerate(test_entries):
        char = entry["character"]
        slug = f"{idx:03d}_{entry['f0_band']}_{slugify(char)}"
        out_dir = ARTIFACTS / "listening" / slug
        out_dir.mkdir(parents=True, exist_ok=True)
        gt_paths = gallery_116[char]
        clip_i = test_cache.primary_clip[idx]
        ref_clip_f0 = float(test_cache.clip_f0_hz[clip_i])

        tok_map = {
            "native_1clip": test_cache.get_clip_state(clip_i).to(device="cuda", dtype=teacher.dtype),
            "oracle_multiclip_k32": oracle_tok_f[idx],
            "zs_1clip_k8": zs_tok_c[idx],
            "zs_1clip_k32": zs_tok_f[idx],
            "zs_ttr_1clip_k32": ttr_tok_f[idx],
            "zs_3clip_k32": zs3_tok_f[idx],
        }
        fixed_frames = None
        cond_rep = {}
        for cond in CONDITIONS:
            wav, sr, frames = synthesize_from_tokens(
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
            if fixed_frames is None:
                fixed_frames = frames
            p = out_dir / f"{cond}.wav"
            save_wav(p, wav, sr)
            ac = acoustic_summary(wav, sr)
            st_cat = (
                abs(12.0 * np.log2(ac["f0_median_hz"] / entry["f0_median_hz"]))
                if (ac["f0_median_hz"] is not None and entry["f0_median_hz"] is not None)
                else None
            )
            st_ref = (
                abs(12.0 * np.log2(ac["f0_median_hz"] / ref_clip_f0))
                if (ac["f0_median_hz"] is not None and math.isfinite(ref_clip_f0) and ref_clip_f0 > 0)
                else None
            )
            if st_cat is not None:
                agg_cat_f0[cond].append(float(st_cat))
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
                "source": entry["source"],
                "f0_band": entry["f0_band"],
                "catalog_f0_hz": entry["f0_median_hz"],
                "ref_clip_f0_hz": round(ref_clip_f0, 2) if math.isfinite(ref_clip_f0) else None,
                "slug": slug,
                "gt_wav": gt_paths[0],
                "gt_wavs": gt_paths,
                "conditions": cond_rep,
            }
        )
        if (idx + 1) % 20 == 0 or idx + 1 == len(test_entries):
            print(f"Synthesized {idx + 1}/{len(test_entries)} test chars...", flush=True)

    syn_summary = {
        "evaluated_characters": len(cases),
        "mean_scores": {
            c: {
                "mean_f0_err_catalog_st": round(float(np.mean(agg_cat_f0[c])), 3),
                "median_f0_err_catalog_st": round(float(np.median(agg_cat_f0[c])), 3),
                "mean_f0_err_refclip_st": round(float(np.mean(agg_ref_f0[c])), 3),
                "median_f0_err_refclip_st": round(float(np.median(agg_ref_f0[c])), 3),
            }
            for c in CONDITIONS
        },
        "cases": cases,
    }
    atomic_json(ROOT / "synthesis_eval.json", syn_summary)
    print("Test116 F0 summary:", syn_summary["mean_scores"], flush=True)

    # 5. Deterministic 4-Band-Stratified 1-Clip Direct 4-Axis Bipolar Steering + 2D Pitch x Brightness
    anchor_chars = cohorts["steering_anchors_4band"]
    anchor_idx = [test_names.index(c) for c in anchor_chars]
    axes_spec = [
        ("pitch", 0, 1, 0, engine.axis_unit_steps["pitch"]),
        ("voiced_brightness", 2, 3, 1, engine.axis_unit_steps["brightness"]),
        ("voiced_breathiness", 4, 5, 2, engine.axis_unit_steps["breathiness"]),
        ("pitch_expressiveness", 6, 7, 3, engine.axis_unit_steps["expressiveness"]),
    ]

    steering_systems = {}
    for sys_name, z_src in (("zs_1clip", zs_z_full), ("zs_ttr_1clip", ttr_z_full)):
        print(f"\n=== [TEST 116] 1-CLIP 4-AXIS BIPOLAR STEERING ({sys_name}) ===", flush=True)
        sys_axes = {}
        for axis_name, pos_i, neg_i, target_i, u_step in axes_spec:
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
                f"  [{sys_name:12s} | {axis_name:20s}] rho_orth={res['mean_spearman_full']} | "
                f"rho_raw={res['mean_spearman_raw']} | span={res['mean_span_neg2_to_pos2']:+.2f} {res['unit']} | "
                f"1x={res['mean_abs_shift_1x']}",
                flush=True,
            )
        steering_systems[sys_name] = {"axes": sys_axes}

    print("\n=== [TEST 116] 1-CLIP TTR 2D COMPOSITIONAL STEERING ===", flush=True)
    comp_2d = []
    for a_char in cohorts["steering_2d_anchors"]:
        ci = test_names.index(a_char)
        res2d = evaluate_compositional_2d_multi(
            teacher=teacher,
            tokenizer=tokenizer,
            codec=codec,
            decode_fn=lambda zv: decoder.decode_sparse(zv[None])[0],
            anchor_name=a_char,
            z_base=ttr_z_full[ci],
            axis_a=("pitch", 0, 1, engine.axis_unit_steps["pitch"], 0),
            axis_b=("bright", 2, 3, engine.axis_unit_steps["brightness"], 1),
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
            "split": "test",
            "n_characters": len(test_names),
            "latency_ms_per_char": {
                "zs_1clip_batched_mean": round(zs_batched_ms, 2),
                "zs_1clip_single_mean": round(float(np.mean(zs_single_times)), 2),
                "zs_1clip_single_p50": round(float(np.median(zs_single_times)), 2),
                "zs_1clip_single_p95": round(float(np.percentile(zs_single_times, 95)), 2),
                "zs_3clip_mean": round(float(np.mean(zs3_times)), 2),
                "zs_3clip_p50": round(float(np.median(zs3_times)), 2),
                "zs_3clip_p95": round(float(np.percentile(zs3_times, 95)), 2),
                "ttr_mean": round(float(np.mean(ttr_times)), 1),
                "ttr_p50": round(float(np.median(ttr_times)), 1),
                "ttr_p95": round(float(np.percentile(ttr_times, 95)), 1),
            },
            "ttr_diagnostics": {
                "mean_keep_fine_of_24": round(float(np.mean(keep_fine_counts)), 2),
                "mean_best_step": round(float(np.mean(best_steps)), 2),
                "step0_fallback_count": int(sum(s == 0 for s in best_steps)),
            },
            "multiclip_consistency_all116": {
                "z_fine_cosine_mean": round(float(np.mean(clip_cons_z)), 4),
                "tokens_full_cosine_mean": round(float(np.mean(clip_cons_tok)), 4),
            },
            "probing": {
                "oracle_multiclip": probe_inferred(oracle_z_full),
                "zs_1clip": probe_inferred(zs_z_full),
                "zs_ttr_1clip": probe_inferred(ttr_z_full),
                "zs_3clip": probe_inferred(zs3_z_full),
            },
            "heldout_test_fm": fm_summary,
        },
    )
    print("\nSaved exp/011 eval_summary.json, synthesis_eval.json & steering_eval.json!", flush=True)


if __name__ == "__main__":
    main()
