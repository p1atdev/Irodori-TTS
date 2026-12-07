#!/usr/bin/env python3
"""Stage 3: Quantitative evaluation, bottleneck upper-bound, novelty check, and extension smoke tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from irodori_tts.inference_runtime import save_wav

from exp.lib.eval_sref import (
    EVAL_SREF_SEEDS,
    EVAL_TEXTS,
    F0_BANDS,
    compute_audio_health_and_f0,
    evaluate_condition,
    extract_ecapa_embeddings,
    generation_seed,
)
from exp.lib.paths import (
    AUDIO_MANIFEST_PATH,
    DATASET_ROOT,
    OUTPUTS_ROOT,
)
from exp.lib.tts import LoadedTTSRuntime, load_tts_runtime, synthesize_with_info
from model_sref import CanonicalSpeakerBottleneck
from prior_sref import (
    BaseSrefPrior,
    F0BalancedFlowPrior,
    F0BalancedGMMPrior,
    F0BalancedSpherePrior,
)

OUT_DIR = OUTPUTS_ROOT / "002_aligned_bottleneck_and_flow_prior"
STAGE1_CKPT = OUT_DIR / "stage1" / "decoder_and_codes.pt"
F0_JSON = OUT_DIR / "train_char_f0.json"
PRIORS_DIR = OUT_DIR / "priors"
AUDIO_DIR = OUT_DIR / "audio"
EVAL_DIR = OUT_DIR / "eval"
ECAPA_TMP_DIR = OUT_DIR / "tmp" / "ecapa"
RESULTS_PATH = EXP_DIR / "results.json"

SYNTH_PARAMS = {
    "num_steps": 32,
    "cfg_guidance_mode": "independent",
    "cfg_scale_text": 3.0,
    "cfg_scale_speaker": 5.0,
    "cfg_scale_caption": 0.0,
    "max_seconds": 12.0,
}


def _char_slug(char_group: str) -> str:
    return char_group.replace(":", "__").replace("/", "_")


def select_balanced_train_recon_chars(
    f0_json: Path,
    char_groups: list[str],
    *,
    per_band: int = 4,
) -> list[dict]:
    """Deterministically select 16 train characters (4 per F0 band) for bottleneck upper-bound check."""
    f0_data = json.loads(f0_json.read_text())["characters"]
    char_to_idx = {cg: i for i, cg in enumerate(char_groups)}
    by_band: dict[int, list[str]] = defaultdict(list)
    for cg in char_groups:
        by_band[int(f0_data[cg]["band_idx"])].append(cg)

    selected: list[dict] = []
    for bidx in range(len(F0_BANDS)):
        pool = sorted(
            by_band[bidx],
            key=lambda c: hashlib.sha256(f"sref_exp002_recon|{c}".encode()).digest(),
        )
        for cg in pool[:per_band]:
            selected.append(
                {
                    "char_idx": char_to_idx[cg],
                    "character_group": cg,
                    "slug": _char_slug(cg),
                    "band_idx": bidx,
                    "band_name": f0_data[cg]["band_name"],
                    "train_f0_hz": f0_data[cg]["f0_median_hz"],
                }
            )
    return selected


def synthesize_seed_condition(
    runtime: LoadedTTSRuntime,
    condition_name: str,
    seed_tokens_list: list[tuple[str | int, torch.Tensor]],
    *,
    skip_existing: bool = True,
) -> list[dict]:
    cond_audio_dir = AUDIO_DIR / condition_name
    cond_audio_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    t0 = time.time()
    synth_count = 0

    for seed_idx, (seed_id, speaker_tokens) in enumerate(seed_tokens_list):
        if isinstance(seed_id, int):
            prefix = f"seed_{seed_id}"
        else:
            prefix = f"seed_{seed_idx:02d}_{seed_id}"
        for text_idx, text in enumerate(EVAL_TEXTS):
            wav_path = cond_audio_dir / f"{prefix}_text_{text_idx}.wav"
            if not (skip_existing and wav_path.is_file()):
                audio, _ = synthesize_with_info(
                    runtime.model,
                    runtime.tokenizer,
                    runtime.codec,
                    speaker_tokens,
                    text,
                    caption="",
                    caption_tokenizer=runtime.caption_tokenizer,
                    seed=generation_seed(seed_idx, text_idx),
                    **SYNTH_PARAMS,
                )
                save_wav(wav_path, audio, runtime.codec.sample_rate)
                synth_count += 1
            records.append(
                {
                    "seed_idx": seed_idx,
                    "seed_id": seed_id,
                    "text_idx": text_idx,
                    "text": text,
                    "wav_path": str(wav_path),
                }
            )

    print(
        f"[synth] {condition_name}: {len(records)} files "
        f"(newly generated={synth_count}, {time.time() - t0:.1f}s)",
        flush=True,
    )
    return records


def build_conditions(
    bottleneck: CanonicalSpeakerBottleneck,
    char_groups: list[str],
    p1: F0BalancedSpherePrior,
    p2: F0BalancedGMMPrior,
    p3: F0BalancedFlowPrior,
) -> tuple[dict[str, list[tuple[str | int, torch.Tensor]]], list[dict]]:
    recon_chars = select_balanced_train_recon_chars(F0_JSON, char_groups, per_band=4)
    recon_seeds: list[tuple[str | int, torch.Tensor]] = []
    with torch.no_grad():
        for info in recon_chars:
            u = bottleneck.char_codes.weight[info["char_idx"]].unsqueeze(0)
            toks = bottleneck.decode(u).cpu()
            recon_seeds.append((info["slug"], toks))

    seeds = list(EVAL_SREF_SEEDS)
    conditions: dict[str, list[tuple[str | int, torch.Tensor]]] = {
        "stage1_train_recon": recon_seeds,
        "P1_f0_balanced_sphere": [
            (s, p1.generate(s, bottleneck, strength=1.0).cpu()) for s in seeds
        ],
        "P2_f0_balanced_gmm_t0.85": [
            (s, p2.generate(s, bottleneck, temperature=0.85).cpu()) for s in seeds
        ],
        "P2_f0_balanced_gmm_t1.0": [
            (s, p2.generate(s, bottleneck, temperature=1.0).cpu()) for s in seeds
        ],
        "P3_f0_balanced_flow_t0.9": [
            (s, p3.generate(s, bottleneck, temperature=0.9).cpu()) for s in seeds
        ],
        "P3_f0_balanced_flow_t1.0": [
            (s, p3.generate(s, bottleneck, temperature=1.0).cpu()) for s in seeds
        ],
    }
    return conditions, recon_chars


def choose_best_prior(reports: dict[str, dict]) -> str:
    """Rank prior conditions primarily by ECAPA UttGap, Proto@1, and F0 band spread."""
    prior_names = [k for k in reports if k.startswith("P")]
    if not prior_names:
        raise ValueError("No prior reports available.")

    def _score(name: str) -> tuple[float, float, float]:
        r = reports[name]
        ec = r.get("ecapa") or {}
        f0 = r.get("f0") or {}
        ratios = list((f0.get("f0_band_ratios") or {}).values())
        min_band = min(ratios) if ratios else 0.0
        utt_gap = float(ec.get("utt_consistency_diversity_gap") or -1.0)
        proto1 = float(ec.get("retrieval_seed_proto_top1") or 0.0)
        fail = float((r.get("health") or {}).get("failure_rate") or 1.0)
        # Prefer zero/low fail, positive min_band (no collapsed <160Hz), high UttGap + Proto@1
        return (-fail, min(min_band, 0.125), utt_gap + 0.25 * proto1)

    return max(prior_names, key=_score)


def run_novelty_check(
    prior_name: str,
    prior: BaseSrefPrior,
    prior_kwargs: dict,
    bottleneck: CanonicalSpeakerBottleneck,
    char_groups: list[str],
    *,
    ecapa_npz_path: Path,
) -> dict:
    """Measure latent NN distance ratio and real-train-speaker ECAPA cosine similarity."""
    codes = bottleneck.get_all_codes()
    seeds = list(EVAL_SREF_SEEDS)
    u_seeds = np.stack([prior.sample_u(s, **prior_kwargs) for s in seeds], axis=0)

    # 1. Latent-space NN distances
    diff = u_seeds[:, None, :] - codes[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)  # (16, 928)
    order = np.argsort(dists, axis=1)

    # Train-to-train NN1 reference
    d_tr = np.linalg.norm(codes[:, None, :] - codes[None, :, :], axis=-1)
    np.fill_diagonal(d_tr, 1e9)
    train_nn1_mean = float(d_tr.min(axis=1).mean())

    # 2. Load generated seed ECAPA embeddings from eval cache
    gen_data = np.load(ecapa_npz_path, allow_pickle=True)
    gen_emb = gen_data["embeddings"].reshape(len(seeds), len(EVAL_TEXTS), -1)
    gen_val = gen_data["valid"].reshape(len(seeds), len(EVAL_TEXTS))

    gen_seed_means: list[np.ndarray] = []
    for i in range(len(seeds)):
        vecs = gen_emb[i][gen_val[i]]
        m = vecs.mean(axis=0)
        gen_seed_means.append(m / max(float(np.linalg.norm(m)), 1e-8))

    # 3. Collect Top-3 nearest train characters per seed and extract their real-audio ECAPA
    needed_chars: set[str] = set()
    top3_per_seed: list[list[tuple[str, float]]] = []
    for i in range(len(seeds)):
        top3 = []
        for rank in range(3):
            cidx = int(order[i, rank])
            top3.append((char_groups[cidx], float(dists[i, cidx])))
            needed_chars.add(char_groups[cidx])
        top3_per_seed.append(top3)

    # Find 3 train audio files per needed character
    by_char: dict[str, list[tuple[int, float, str]]] = defaultdict(list)
    with open(AUDIO_MANIFEST_PATH) as f:
        for line in f:
            row = json.loads(line)
            cg = row["character_group"]
            if cg not in needed_chars:
                continue
            if row.get("utterance_split") != "train":
                continue
            dur = float(row.get("duration_seconds", 0.0))
            by_char[cg].append(
                (0 if 2.0 <= dur <= 10.0 else 1, abs(dur - 4.5), str(DATASET_ROOT / row["audio_path"]))
            )

    train_audio_paths: list[Path] = []
    path_owner: list[str] = []
    for cg in sorted(needed_chars):
        items = sorted(by_char[cg], key=lambda x: (x[0], x[1], x[2]))[:3]
        for _, _, ap in items:
            train_audio_paths.append(Path(ap))
            path_owner.append(cg)

    tr_embs, tr_valid, err = extract_ecapa_embeddings(
        train_audio_paths,
        tmp_dir=ECAPA_TMP_DIR,
        cache_npz=EVAL_DIR / f"novelty_{prior_name}_train_ecapa.npz",
    )
    if tr_embs is None or tr_valid is None:
        raise RuntimeError(f"ECAPA failed during novelty check: {err}")

    char_ecapa_vecs: dict[str, list[np.ndarray]] = defaultdict(list)
    for cg, emb, ok in zip(path_owner, tr_embs, tr_valid, strict=True):
        if ok:
            char_ecapa_vecs[cg].append(emb)
    char_ecapa_mean: dict[str, np.ndarray] = {}
    for cg, vecs in char_ecapa_vecs.items():
        m = np.mean(vecs, axis=0)
        char_ecapa_mean[cg] = m / max(float(np.linalg.norm(m)), 1e-8)

    per_seed_novelty: list[dict] = []
    d1_list: list[float] = []
    d1_d2_ratios: list[float] = []
    top1_cos_list: list[float] = []
    max_top3_cos_list: list[float] = []

    for i, s in enumerate(seeds):
        d1 = float(dists[i, order[i, 0]])
        d2 = float(dists[i, order[i, 1]])
        d1_list.append(d1)
        d1_d2_ratios.append(d1 / max(d2, 1e-8))

        top3_cos = []
        for cg, dist in top3_per_seed[i]:
            cos = float(np.dot(gen_seed_means[i], char_ecapa_mean[cg])) if cg in char_ecapa_mean else float("nan")
            top3_cos.append({"character_group": cg, "latent_dist": round(dist, 4), "ecapa_cos": round(cos, 4)})
        c_top1 = top3_cos[0]["ecapa_cos"]
        c_max3 = max(x["ecapa_cos"] for x in top3_cos if np.isfinite(x["ecapa_cos"]))
        top1_cos_list.append(c_top1)
        max_top3_cos_list.append(c_max3)
        per_seed_novelty.append(
            {
                "seed": s,
                "nn1_dist": round(d1, 4),
                "nn2_dist": round(d2, 4),
                "nn1_over_nn2": round(d1 / max(d2, 1e-8), 4),
                "top1_nn_ecapa_cos": round(c_top1, 4),
                "max_top3_nn_ecapa_cos": round(c_max3, 4),
                "top3": top3_cos,
            }
        )

    return {
        "prior": prior_name,
        "train_to_train_nn1_dist_mean": round(train_nn1_mean, 4),
        "seed_to_train_nn1_dist_mean": round(float(np.mean(d1_list)), 4),
        "seed_to_train_nn1_dist_min": round(float(np.min(d1_list)), 4),
        "seed_to_train_nn1_over_nn2_mean": round(float(np.mean(d1_d2_ratios)), 4),
        "nearest_train_top1_ecapa_cos_mean": round(float(np.mean(top1_cos_list)), 4),
        "nearest_train_top1_ecapa_cos_max": round(float(np.max(top1_cos_list)), 4),
        "nearest_train_top3_ecapa_cos_mean": round(float(np.mean(max_top3_cos_list)), 4),
        "nearest_train_top3_ecapa_cos_max": round(float(np.max(max_top3_cos_list)), 4),
        "per_seed": per_seed_novelty,
    }


def run_extension_smoke(
    runtime: LoadedTTSRuntime,
    prior_name: str,
    prior: BaseSrefPrior,
    prior_kwargs: dict,
    bottleneck: CanonicalSpeakerBottleneck,
    best_report: dict,
    *,
    skip_synth: bool = False,
    skip_ecapa: bool = False,
) -> dict:
    """Smoke-test seed blending and caption coexistence on the best prior."""
    smoke_dir = AUDIO_DIR / f"smoke_{prior_name}"
    smoke_dir.mkdir(parents=True, exist_ok=True)

    f0s = best_report["f0"]["per_seed_f0_hz"]
    seeds = list(EVAL_SREF_SEEDS)
    low_idx = int(np.argmin(f0s))
    high_idx = int(np.argmax(f0s))
    seed_low = seeds[low_idx]
    seed_high = seeds[high_idx]

    # Pick a seed with high consistency for caption test (or mid seed)
    mid_idx = int(np.argsort(f0s)[len(f0s) // 2])
    seed_cap = seeds[mid_idx]

    blend_text = EVAL_TEXTS[0]
    cap_text = EVAL_TEXTS[0]

    blend_items: list[dict] = []
    for alpha in (0.0, 0.5, 1.0):
        wav_p = smoke_dir / f"blend_{seed_low}_to_{seed_high}_a{alpha:.1f}.wav"
        if not skip_synth and not wav_p.is_file():
            toks = prior.blend(
                [(seed_low, 1.0 - alpha), (seed_high, alpha)],
                bottleneck,
                **prior_kwargs,
            ).to(runtime.device)
            audio, _ = synthesize_with_info(
                runtime.model,
                runtime.tokenizer,
                runtime.codec,
                toks,
                blend_text,
                caption="",
                caption_tokenizer=runtime.caption_tokenizer,
                seed=7001,
                **SYNTH_PARAMS,
            )
            save_wav(wav_p, audio, runtime.codec.sample_rate)
        h = compute_audio_health_and_f0(wav_p, blend_text)
        h.pop("voiced_f0_values", None)
        blend_items.append(
            {
                "alpha": alpha,
                "seed_low": seed_low,
                "seed_high": seed_high,
                "wav_path": str(wav_p),
                "f0_median_hz": None if not np.isfinite(h["f0_median_hz"]) else round(h["f0_median_hz"], 1),
                "duration_sec": h["duration_sec"],
                "healthy": h["healthy"],
            }
        )

    captions = [
        ("neutral_empty", "", 0.0),
        ("calm_low_slow", "落ち着いた低いトーンでゆっくり話す", 3.0),
        ("bright_energetic", "明るく元気いっぱいに楽しそうに話す", 3.0),
    ]
    cap_items: list[dict] = []
    for tag, cap_str, cfg_cap in captions:
        wav_p = smoke_dir / f"caption_seed_{seed_cap}_{tag}.wav"
        if not skip_synth and not wav_p.is_file():
            toks = prior.generate(seed_cap, bottleneck, **prior_kwargs).to(runtime.device)
            params = dict(SYNTH_PARAMS)
            params["cfg_scale_caption"] = cfg_cap
            audio, _ = synthesize_with_info(
                runtime.model,
                runtime.tokenizer,
                runtime.codec,
                toks,
                cap_text,
                caption=cap_str,
                caption_tokenizer=runtime.caption_tokenizer,
                seed=8001,
                **params,
            )
            save_wav(wav_p, audio, runtime.codec.sample_rate)
        h = compute_audio_health_and_f0(wav_p, cap_text)
        h.pop("voiced_f0_values", None)
        cap_items.append(
            {
                "tag": tag,
                "seed": seed_cap,
                "caption": cap_str,
                "cfg_scale_caption": cfg_cap,
                "wav_path": str(wav_p),
                "f0_median_hz": None if not np.isfinite(h["f0_median_hz"]) else round(h["f0_median_hz"], 1),
                "duration_sec": h["duration_sec"],
                "healthy": h["healthy"],
            }
        )

    if not skip_ecapa:
        all_paths = [Path(x["wav_path"]) for x in blend_items + cap_items]
        embs, valid, err = extract_ecapa_embeddings(
            all_paths,
            tmp_dir=ECAPA_TMP_DIR,
            cache_npz=EVAL_DIR / f"smoke_{prior_name}_ecapa.npz",
        )
        if embs is not None and valid is not None:
            e_low, e_mid, e_high = embs[0], embs[1], embs[2]
            blend_items[1]["cos_to_low"] = round(float(np.dot(e_mid, e_low)), 4)
            blend_items[1]["cos_to_high"] = round(float(np.dot(e_mid, e_high)), 4)
            e_base = embs[3]
            for idx, item in enumerate(cap_items):
                item["cos_to_empty_caption"] = round(float(np.dot(embs[3 + idx], e_base)), 4)

    return {
        "prior": prior_name,
        "blend": blend_items,
        "caption": cap_items,
    }


def _prior_lookup(
    p1: F0BalancedSpherePrior,
    p2: F0BalancedGMMPrior,
    p3: F0BalancedFlowPrior,
) -> dict[str, tuple[BaseSrefPrior, dict]]:
    return {
        "P1_f0_balanced_sphere": (p1, {"strength": 1.0}),
        "P2_f0_balanced_gmm_t0.85": (p2, {"temperature": 0.85}),
        "P2_f0_balanced_gmm_t1.0": (p2, {"temperature": 1.0}),
        "P3_f0_balanced_flow_t0.9": (p3, {"temperature": 0.9}),
        "P3_f0_balanced_flow_t1.0": (p3, {"temperature": 1.0}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 evaluation for exp/002.")
    parser.add_argument("--stage1-ckpt", type=Path, default=STAGE1_CKPT)
    parser.add_argument("--priors-dir", type=Path, default=PRIORS_DIR)
    parser.add_argument("--skip-synth", action="store_true")
    parser.add_argument("--skip-ecapa", action="store_true")
    parser.add_argument("--skip-novelty", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--reuse-eval-metrics", action="store_true")
    parser.add_argument("--only-novelty-and-smoke-ecapa", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bottleneck, char_groups, _ = CanonicalSpeakerBottleneck.load_checkpoint(
        args.stage1_ckpt, device="cpu"
    )
    bottleneck.eval()
    p1 = F0BalancedSpherePrior.load(args.priors_dir / "P1_f0_balanced_sphere.npz")
    p2 = F0BalancedGMMPrior.load(args.priors_dir / "P2_f0_balanced_gmm.npz")
    p3 = F0BalancedFlowPrior.load(args.priors_dir / "P3_f0_balanced_flow.pt", device="cpu")
    prior_map = _prior_lookup(p1, p2, p3)
    conditions, recon_chars = build_conditions(bottleneck, char_groups, p1, p2, p3)

    runtime: LoadedTTSRuntime | None = None
    if not args.skip_synth:
        runtime = load_tts_runtime(device=str(device))

    reports: dict[str, dict] = {}
    if args.only_novelty_and_smoke_ecapa or args.reuse_eval_metrics:
        for cond_name in conditions:
            m_path = EVAL_DIR / cond_name / "metrics.json"
            if m_path.is_file():
                reports[cond_name] = json.loads(m_path.read_text())
    else:
        for cond_name, seed_tokens in conditions.items():
            if not args.skip_synth:
                assert runtime is not None
                records = synthesize_seed_condition(runtime, cond_name, seed_tokens, skip_existing=True)
            else:
                cond_audio_dir = AUDIO_DIR / cond_name
                records = []
                for seed_idx, (seed_id, _) in enumerate(seed_tokens):
                    prefix = f"seed_{seed_id}" if isinstance(seed_id, int) else f"seed_{seed_idx:02d}_{seed_id}"
                    for text_idx, text in enumerate(EVAL_TEXTS):
                        records.append(
                            {
                                "seed_idx": seed_idx,
                                "seed_id": seed_id,
                                "text_idx": text_idx,
                                "text": text,
                                "wav_path": str(cond_audio_dir / f"{prefix}_text_{text_idx}.wav"),
                            }
                        )
            reports[cond_name] = evaluate_condition(
                cond_name,
                records,
                num_seeds=len(seed_tokens),
                num_texts=len(EVAL_TEXTS),
                runtime=runtime,
                ecapa_tmp_dir=ECAPA_TMP_DIR,
                eval_dir=EVAL_DIR / cond_name,
                run_ecapa=not args.skip_ecapa,
            )

    best_prior = choose_best_prior(reports)
    print(f"[eval] Best prior selected: {best_prior}", flush=True)

    # Smoke tests (synthesis if runtime available, else health/ECAPA on existing)
    best_obj, best_kwargs = prior_map[best_prior]
    smoke = None
    if not args.skip_smoke:
        smoke = run_extension_smoke(
            runtime,
            best_prior,
            best_obj,
            best_kwargs,
            bottleneck,
            reports[best_prior],
            skip_synth=args.skip_synth,
            skip_ecapa=args.skip_ecapa,
        )

    novelty = None
    novelty_all: dict[str, dict] = {}
    if not args.skip_novelty and not args.skip_ecapa:
        for pname in ("P1_f0_balanced_sphere", "P2_f0_balanced_gmm_t1.0", "P3_f0_balanced_flow_t1.0"):
            p_obj, p_kw = prior_map[pname]
            nov = run_novelty_check(
                pname,
                p_obj,
                p_kw,
                bottleneck,
                char_groups,
                ecapa_npz_path=EVAL_DIR / pname / "ecapa_embeddings.npz",
            )
            novelty_all[pname] = nov
            print(
                f"[novelty] {pname}: nn1_dist={nov['seed_to_train_nn1_dist_mean']} "
                f"(train_nn1={nov['train_to_train_nn1_dist_mean']}), "
                f"top1_ecapa_cos={nov['nearest_train_top1_ecapa_cos_mean']} "
                f"(max={nov['nearest_train_top1_ecapa_cos_max']})",
                flush=True,
            )
        novelty = novelty_all.get(best_prior)
        if novelty is None:
            novelty = run_novelty_check(
                best_prior,
                best_obj,
                best_kwargs,
                bottleneck,
                char_groups,
                ecapa_npz_path=EVAL_DIR / best_prior / "ecapa_embeddings.npz",
            )
            novelty_all[best_prior] = novelty

    # Strip utterance-level lists from top-level results.json to keep it clean and readable
    compact_reports = {}
    for k, v in reports.items():
        compact_reports[k] = {kk: vv for kk, vv in v.items() if kk != "utterances"}

    results_payload = {
        "experiment": "002_aligned_bottleneck_and_flow_prior",
        "best_prior": best_prior,
        "recon_chars": recon_chars,
        "conditions": compact_reports,
        "novelty": novelty,
        "novelty_comparison": novelty_all,
        "extension_smoke": smoke,
    }
    RESULTS_PATH.write_text(json.dumps(results_payload, ensure_ascii=False, indent=2) + "\n")
    print(f"[eval] Saved results to {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
