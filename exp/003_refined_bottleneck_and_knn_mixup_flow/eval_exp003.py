#!/usr/bin/env python3
"""Stage 3 (exp/003): 16-seed Pareto comparison, novelty check, 32-unseen-seed check, and smoke tests."""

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
    compute_speaker_metrics,
    evaluate_condition,
    extract_ecapa_embeddings,
    generation_seed,
)
from exp.lib.paths import AUDIO_MANIFEST_PATH, DATASET_ROOT, OUTPUTS_ROOT
from exp.lib.tts import LoadedTTSRuntime, load_tts_runtime, synthesize_with_info
from model_sref import CanonicalSpeakerBottleneck
from prior_sref import BaseSrefPrior, F0BalancedFlowPrior, F0BalancedGMMPrior

OUT_DIR = OUTPUTS_ROOT / "003_refined_bottleneck_and_knn_mixup_flow"
STAGE1_CKPT = OUT_DIR / "stage1" / "decoder_and_codes.pt"
DECODER_ONLY_CKPT = OUT_DIR / "stage1" / "decoder_only.pt"
F0_JSON = OUTPUTS_ROOT / "002_aligned_bottleneck_and_flow_prior" / "train_char_f0.json"
PRIORS_DIR = OUT_DIR / "priors"
AUDIO_DIR = OUT_DIR / "audio"
EVAL_DIR = OUT_DIR / "eval"
ECAPA_TMP_DIR = OUT_DIR / "tmp" / "ecapa"
RESULTS_PATH = EXP_DIR / "results.json"

UNSEEN_32_SEEDS: tuple[int, ...] = tuple(range(100000, 100032))
UNSEEN_2_TEXTS: tuple[str, ...] = EVAL_TEXTS[:2]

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
    """Deterministically select the exact same 16 train characters (4 per F0 band) as exp/002."""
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
    runtime: LoadedTTSRuntime | None,
    condition_name: str,
    seed_tokens_list: list[tuple[str | int, torch.Tensor]],
    *,
    texts: tuple[str, ...] = EVAL_TEXTS,
    skip_synth: bool = False,
    skip_existing: bool = True,
) -> list[dict]:
    cond_audio_dir = AUDIO_DIR / condition_name
    cond_audio_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    t0 = time.time()
    synth_count = 0

    for seed_idx, (seed_id, speaker_tokens) in enumerate(seed_tokens_list):
        prefix = f"seed_{seed_id}" if isinstance(seed_id, int) else f"seed_{seed_idx:02d}_{seed_id}"
        for text_idx, text in enumerate(texts):
            wav_path = cond_audio_dir / f"{prefix}_text_{text_idx}.wav"
            if not skip_synth and not (skip_existing and wav_path.is_file()):
                assert runtime is not None
                audio, _ = synthesize_with_info(
                    runtime.model,
                    runtime.tokenizer,
                    runtime.codec,
                    speaker_tokens.to(device=runtime.device, dtype=runtime.model.dtype),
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


def load_priors(priors_dir: Path) -> dict[str, tuple[BaseSrefPrior, dict, Path]]:
    p2_path = priors_dir / "P2_gmm.npz"
    p3a_path = priors_dir / "P3a_flow_smooth020.pt"
    p3b_path = priors_dir / "P3b_flow_smooth050.pt"
    p3c_path = priors_dir / "P3c_knn_mixup_flow.pt"

    p2 = F0BalancedGMMPrior.load(p2_path)
    p3a = F0BalancedFlowPrior.load(p3a_path, device="cpu")
    p3b = F0BalancedFlowPrior.load(p3b_path, device="cpu")
    p3c = F0BalancedFlowPrior.load(p3c_path, device="cpu")

    return {
        "P2_gmm_t1.0": (p2, {"temperature": 1.0}, p2_path),
        "P3a_flow_smooth020_t1.0": (p3a, {"temperature": 1.0}, p3a_path),
        "P3b_flow_smooth050_t1.0": (p3b, {"temperature": 1.0}, p3b_path),
        "P3c_knn_mixup_flow_t0.9": (p3c, {"temperature": 0.9}, p3c_path),
        "P3c_knn_mixup_flow_t1.0": (p3c, {"temperature": 1.0}, p3c_path),
    }


def build_conditions(
    bottleneck: CanonicalSpeakerBottleneck,
    char_groups: list[str],
    prior_map: dict[str, tuple[BaseSrefPrior, dict, Path]],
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
    }
    for cond_name, (prior_obj, prior_kwargs, _) in prior_map.items():
        conditions[cond_name] = [
            (s, prior_obj.generate(s, bottleneck, **prior_kwargs).cpu()) for s in seeds
        ]
    return conditions, recon_chars


def run_novelty_check(
    label: str,
    prior: BaseSrefPrior,
    prior_kwargs: dict,
    bottleneck: CanonicalSpeakerBottleneck,
    char_groups: list[str],
    *,
    seeds: list[int],
    num_texts: int,
    ecapa_npz_path: Path,
) -> dict:
    """Measure latent NN distances and real-train-speaker ECAPA cosine similarity."""
    codes = bottleneck.get_all_codes()
    u_seeds = np.stack([prior.sample_u(s, **prior_kwargs) for s in seeds], axis=0)

    diff = u_seeds[:, None, :] - codes[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)  # (M, 928)
    order = np.argsort(dists, axis=1)

    d_tr = np.linalg.norm(codes[:, None, :] - codes[None, :, :], axis=-1)
    np.fill_diagonal(d_tr, 1e9)
    train_nn1_mean = float(d_tr.min(axis=1).mean())

    gen_data = np.load(ecapa_npz_path, allow_pickle=True)
    gen_emb = gen_data["embeddings"].reshape(len(seeds), num_texts, -1)
    gen_val = gen_data["valid"].reshape(len(seeds), num_texts)

    gen_seed_means: list[np.ndarray] = []
    for i in range(len(seeds)):
        vecs = gen_emb[i][gen_val[i]]
        m = vecs.mean(axis=0)
        gen_seed_means.append(m / max(float(np.linalg.norm(m)), 1e-8))

    needed_chars: set[str] = set()
    top3_per_seed: list[list[tuple[str, float]]] = []
    for i in range(len(seeds)):
        top3 = []
        for rank in range(3):
            cidx = int(order[i, rank])
            top3.append((char_groups[cidx], float(dists[i, cidx])))
            needed_chars.add(char_groups[cidx])
        top3_per_seed.append(top3)

    by_char: dict[str, list[tuple[int, float, str]]] = defaultdict(list)
    with open(AUDIO_MANIFEST_PATH) as f:
        for line in f:
            row = json.loads(line)
            cg = row["character_group"]
            if cg not in needed_chars or row.get("utterance_split") != "train":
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
        cache_npz=EVAL_DIR / f"novelty_{label}_train_ecapa.npz",
    )
    if tr_embs is None or tr_valid is None:
        raise RuntimeError(f"ECAPA failed during novelty check ({label}): {err}")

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
        "prior": label,
        "num_seeds": len(seeds),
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


def choose_pareto_best_prior(
    reports: dict[str, dict],
    novelty_all: dict[str, dict],
) -> tuple[str, dict[str, dict]]:
    """Select the Pareto-optimal prior balancing consistency/diversity and novelty."""
    prior_names = [k for k in reports if k.startswith("P")]
    if not prior_names:
        raise ValueError("No prior reports available.")

    scoring: dict[str, dict] = {}

    def _num(d: dict, key: str, default: float) -> float:
        val = d.get(key)
        return default if val is None else float(val)

    def _key(name: str) -> tuple[float, float, float]:
        r = reports[name]
        ec = r.get("ecapa") or {}
        f0 = r.get("f0") or {}
        nov = novelty_all.get(name) or {}

        ratios = list((f0.get("f0_band_ratios") or {}).values())
        min_band = min(ratios) if ratios else 0.0
        utt_gap = _num(ec, "utt_consistency_diversity_gap", -1.0)
        proto1 = _num(ec, "retrieval_seed_proto_top1", 0.0)
        fail = _num(r.get("health") or {}, "failure_rate", 1.0)
        top1_mean = _num(nov, "nearest_train_top1_ecapa_cos_mean", 1.0)
        top1_max = _num(nov, "nearest_train_top1_ecapa_cos_max", 1.0)

        # Penalize memorization beyond target novelty envelope (<0.48 mean, <0.72 max)
        nov_penalty = max(0.0, top1_mean - 0.48) * 1.5 + max(0.0, top1_max - 0.72) * 0.5
        pareto_score = utt_gap + 0.25 * proto1 - nov_penalty
        scoring[name] = {
            "utt_gap": round(utt_gap, 4),
            "proto1": round(proto1, 4),
            "min_band": round(min_band, 4),
            "fail": round(fail, 4),
            "top1_ecapa_mean": round(top1_mean, 4),
            "top1_ecapa_max": round(top1_max, 4),
            "nov_penalty": round(nov_penalty, 4),
            "pareto_score": round(pareto_score, 4),
        }
        return (-fail, min(min_band, 0.10), pareto_score)

    best = max(prior_names, key=_key)
    return best, scoring


def run_extension_smoke(
    runtime: LoadedTTSRuntime | None,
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
    mid_idx = int(np.argsort(f0s)[len(f0s) // 2])
    seed_cap = seeds[mid_idx]

    blend_text = EVAL_TEXTS[0]
    cap_text = EVAL_TEXTS[0]

    blend_items: list[dict] = []
    for alpha in (0.0, 0.5, 1.0):
        wav_p = smoke_dir / f"blend_{seed_low}_to_{seed_high}_a{alpha:.1f}.wav"
        if not skip_synth and not wav_p.is_file():
            assert runtime is not None
            toks = prior.blend(
                [(seed_low, 1.0 - alpha), (seed_high, alpha)],
                bottleneck,
                **prior_kwargs,
            ).to(device=runtime.device, dtype=runtime.model.dtype)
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
            assert runtime is not None
            toks = prior.generate(seed_cap, bottleneck, **prior_kwargs).to(
                device=runtime.device, dtype=runtime.model.dtype
            )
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
        embs, valid, _ = extract_ecapa_embeddings(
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

    return {"prior": prior_name, "blend": blend_items, "caption": cap_items}


def _file_size_mb(p: Path) -> float | None:
    if not p.is_file():
        return None
    return round(p.stat().st_size / (1024 * 1024), 3)


def _evaluate_condition_preserving_refiner(
    cond_name: str,
    records: list[dict],
    *,
    num_seeds: int,
    num_texts: int,
    runtime: LoadedTTSRuntime | None,
    eval_dir: Path,
    run_ecapa: bool,
) -> dict:
    report = evaluate_condition(
        cond_name,
        records,
        num_seeds=num_seeds,
        num_texts=num_texts,
        runtime=runtime,
        ecapa_tmp_dir=ECAPA_TMP_DIR,
        eval_dir=eval_dir,
        run_ecapa=run_ecapa,
    )
    ref_npz = eval_dir / "refiner_embeddings.npz"
    if report.get("refiner") is None and ref_npz.is_file():
        data = np.load(ref_npz, allow_pickle=True)
        report["refiner"] = compute_speaker_metrics(
            data["embeddings"], data["valid"], num_seeds, num_texts
        )
        (eval_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 evaluation for exp/003.")
    parser.add_argument("--stage1-ckpt", type=Path, default=STAGE1_CKPT)
    parser.add_argument("--decoder-only-ckpt", type=Path, default=DECODER_ONLY_CKPT)
    parser.add_argument("--priors-dir", type=Path, default=PRIORS_DIR)
    parser.add_argument("--skip-synth", action="store_true")
    parser.add_argument("--skip-ecapa", action="store_true")
    parser.add_argument("--skip-novelty", action="store_true")
    parser.add_argument("--skip-unseen32", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--best-prior", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bottleneck, char_groups, _ = CanonicalSpeakerBottleneck.load_checkpoint(
        args.stage1_ckpt, device="cpu"
    )
    bottleneck.eval()
    if not args.decoder_only_ckpt.is_file():
        bottleneck.save_decoder_only(args.decoder_only_ckpt)

    prior_map = load_priors(args.priors_dir)
    conditions, recon_chars = build_conditions(bottleneck, char_groups, prior_map)

    runtime: LoadedTTSRuntime | None = None
    if not args.skip_synth:
        runtime = load_tts_runtime(device=str(device))

    reports: dict[str, dict] = {}
    for cond_name, seed_tokens in conditions.items():
        records = synthesize_seed_condition(
            runtime,
            cond_name,
            seed_tokens,
            texts=EVAL_TEXTS,
            skip_synth=args.skip_synth,
            skip_existing=True,
        )
        reports[cond_name] = _evaluate_condition_preserving_refiner(
            cond_name,
            records,
            num_seeds=len(seed_tokens),
            num_texts=len(EVAL_TEXTS),
            runtime=runtime,
            eval_dir=EVAL_DIR / cond_name,
            run_ecapa=not args.skip_ecapa,
        )

    novelty_all: dict[str, dict] = {}
    if not args.skip_novelty and not args.skip_ecapa:
        for cond_name, (p_obj, p_kw, _) in prior_map.items():
            nov = run_novelty_check(
                cond_name,
                p_obj,
                p_kw,
                bottleneck,
                char_groups,
                seeds=list(EVAL_SREF_SEEDS),
                num_texts=len(EVAL_TEXTS),
                ecapa_npz_path=EVAL_DIR / cond_name / "ecapa_embeddings.npz",
            )
            novelty_all[cond_name] = nov
            print(
                f"[novelty] {cond_name}: nn1={nov['seed_to_train_nn1_dist_mean']} "
                f"(nn1/nn2={nov['seed_to_train_nn1_over_nn2_mean']}), "
                f"top1_ecapa_cos={nov['nearest_train_top1_ecapa_cos_mean']} "
                f"(max={nov['nearest_train_top1_ecapa_cos_max']})",
                flush=True,
            )

    auto_best_prior, pareto_scoring = choose_pareto_best_prior(reports, novelty_all)
    best_prior = args.best_prior if args.best_prior is not None else auto_best_prior
    best_obj, best_kwargs, best_prior_path = prior_map[best_prior]
    print(f"[eval] Best Pareto prior selected: {best_prior}", flush=True)

    # 32 unseen-seed verification (seeds 100000..100031 x 2 texts = 64 utterances)
    unseen32_report = None
    unseen32_novelty = None
    unseen32_representatives = None
    if not args.skip_unseen32:
        u32_cond = f"unseen32_{best_prior}"
        u32_tokens = [
            (s, best_obj.generate(s, bottleneck, **best_kwargs).cpu())
            for s in UNSEEN_32_SEEDS
        ]
        u32_records = synthesize_seed_condition(
            runtime,
            u32_cond,
            u32_tokens,
            texts=UNSEEN_2_TEXTS,
            skip_synth=args.skip_synth,
            skip_existing=True,
        )
        unseen32_report = _evaluate_condition_preserving_refiner(
            u32_cond,
            u32_records,
            num_seeds=len(UNSEEN_32_SEEDS),
            num_texts=len(UNSEEN_2_TEXTS),
            runtime=runtime,
            eval_dir=EVAL_DIR / u32_cond,
            run_ecapa=not args.skip_ecapa,
        )
        if not args.skip_novelty and not args.skip_ecapa:
            unseen32_novelty = run_novelty_check(
                u32_cond,
                best_obj,
                best_kwargs,
                bottleneck,
                char_groups,
                seeds=list(UNSEEN_32_SEEDS),
                num_texts=len(UNSEEN_2_TEXTS),
                ecapa_npz_path=EVAL_DIR / u32_cond / "ecapa_embeddings.npz",
            )
            # Extract per-seed consistency & F0 for representative/worst identification
            ec_data = np.load(EVAL_DIR / u32_cond / "ecapa_embeddings.npz", allow_pickle=True)
            embs = ec_data["embeddings"].reshape(len(UNSEEN_32_SEEDS), len(UNSEEN_2_TEXTS), -1)
            f0s = unseen32_report["f0"]["per_seed_f0_hz"]
            per_seed_info = []
            for idx, s in enumerate(UNSEEN_32_SEEDS):
                same_cos = float(np.dot(embs[idx, 0], embs[idx, 1]))
                nov_entry = unseen32_novelty["per_seed"][idx]
                per_seed_info.append(
                    {
                        "seed": s,
                        "f0_hz": f0s[idx] if idx < len(f0s) else None,
                        "same_cos": round(same_cos, 4),
                        "top1_ecapa_cos": nov_entry["top1_nn_ecapa_cos"],
                        "nearest_char": nov_entry["top3"][0]["character_group"],
                        "wav_0": str(AUDIO_DIR / u32_cond / f"seed_{s}_text_0.wav"),
                        "wav_1": str(AUDIO_DIR / u32_cond / f"seed_{s}_text_1.wav"),
                    }
                )
            by_f0 = sorted([x for x in per_seed_info if x["f0_hz"] is not None], key=lambda x: x["f0_hz"])
            by_same = sorted(per_seed_info, key=lambda x: x["same_cos"])
            unseen32_representatives = {
                "low_f0": by_f0[0] if by_f0 else None,
                "mid_f0": by_f0[len(by_f0) // 2] if by_f0 else None,
                "high_f0": by_f0[-1] if by_f0 else None,
                "worst_consistency": by_same[0] if by_same else None,
                "best_consistency": by_same[-1] if by_same else None,
                "per_seed": per_seed_info,
            }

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

    dec_only_mb = _file_size_mb(args.decoder_only_ckpt)
    best_prior_mb = _file_size_mb(best_prior_path)
    adapter_sizes = {
        "decoder_only_mb": dec_only_mb,
        "decoder_and_codes_mb": _file_size_mb(args.stage1_ckpt),
        "priors_mb": {k: _file_size_mb(v[2]) for k, v in prior_map.items()},
        "best_prior_mb": best_prior_mb,
        "inference_total_mb": round((dec_only_mb or 0.0) + (best_prior_mb or 0.0), 3),
    }

    compact_reports = {
        k: {kk: vv for kk, vv in v.items() if kk != "utterances"}
        for k, v in reports.items()
    }
    compact_unseen32 = (
        {kk: vv for kk, vv in unseen32_report.items() if kk != "utterances"}
        if unseen32_report is not None
        else None
    )

    results_payload = {
        "experiment": "003_refined_bottleneck_and_knn_mixup_flow",
        "best_prior": best_prior,
        "pareto_scoring": pareto_scoring,
        "adapter_sizes_mb": adapter_sizes,
        "recon_chars": recon_chars,
        "conditions": compact_reports,
        "novelty_comparison": {
            k: {kk: vv for kk, vv in v.items() if kk != "per_seed"}
            for k, v in novelty_all.items()
        },
        "novelty_per_seed_best": novelty_all.get(best_prior),
        "unseen32": {
            "seeds": [UNSEEN_32_SEEDS[0], UNSEEN_32_SEEDS[-1]],
            "num_seeds": len(UNSEEN_32_SEEDS),
            "num_texts": len(UNSEEN_2_TEXTS),
            "report": compact_unseen32,
            "novelty": (
                {kk: vv for kk, vv in unseen32_novelty.items() if kk != "per_seed"}
                if unseen32_novelty is not None
                else None
            ),
            "representatives": unseen32_representatives,
        },
        "extension_smoke": smoke,
    }
    RESULTS_PATH.write_text(json.dumps(results_payload, ensure_ascii=False, indent=2) + "\n")
    print(f"[eval] Saved results to {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
