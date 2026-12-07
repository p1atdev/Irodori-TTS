#!/usr/bin/env python3
"""Experiment 001: sref evaluation suite, calibration baselines, and Krea 2 linear PCA baseline."""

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
import torch.nn.functional as F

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
    evaluate_condition,
    generation_seed,
)
from exp.lib.paths import (
    AUDIO_MANIFEST_PATH,
    CHARACTERS_PATH,
    DATASET_ROOT,
    OUTPUTS_ROOT,
    TRAINING_MANIFEST_PATH,
)
from exp.lib.tts import LoadedTTSRuntime, encode_reference_latents, load_tts_runtime, synthesize_with_info
from sref_space import LinearSrefSpace

SOURCES = ("arknights", "eroge_v2", "fgo", "genshin")

OUT_DIR = OUTPUTS_ROOT / "001_sref_eval_and_linear_baseline"
AUDIO_DIR = OUT_DIR / "audio"
SPACES_DIR = OUT_DIR / "spaces"
EVAL_DIR = OUT_DIR / "eval"
ECAPA_TMP_DIR = OUT_DIR / "tmp" / "ecapa"
COHORT_PATH = OUT_DIR / "cohort.json"
RESULTS_PATH = EXP_DIR / "results.json"


def _char_slug(char_group: str) -> str:
    return char_group.replace(":", "__").replace("/", "_")


def _load_concat_latent(latent_paths: list[str], *, min_frames: int, max_frames: int) -> torch.Tensor:
    pieces: list[torch.Tensor] = []
    total = 0
    for p in latent_paths:
        lat = torch.load(p, map_location="cpu", weights_only=True)
        if lat.ndim == 3 and lat.shape[0] == 1:
            lat = lat[0]
        if lat.ndim != 2 or lat.shape[1] != 32:
            if lat.ndim == 2 and lat.shape[0] == 32:
                lat = lat.transpose(0, 1).contiguous()
            else:
                raise ValueError(f"Unexpected latent shape {tuple(lat.shape)} in {p}")
        pieces.append(lat.float())
        total += int(lat.shape[0])
        if total >= max_frames or total >= min_frames:
            if total >= max_frames:
                break
    concat = torch.cat(pieces, dim=0)
    if concat.shape[0] > max_frames:
        concat = concat[:max_frames]
    return concat


def _pool_speaker_tokens(ref_state: torch.Tensor, k: int) -> np.ndarray:
    """Pool (1, 1 + T_p, 768) ref_state into (K, 768): token 0 + adaptive avg pool over body."""
    if k == 1:
        return ref_state[0, :1].float().cpu().numpy()
    mean_tok = ref_state[:, :1, :].float()
    body = ref_state[:, 1:, :].float().transpose(1, 2)  # (1, 768, T_p)
    pooled_body = F.adaptive_avg_pool1d(body, k - 1).transpose(1, 2)  # (1, K-1, 768)
    out = torch.cat([mean_tok, pooled_body], dim=1)[0]
    return out.cpu().numpy()


def build_validation_cohort(*, force: bool = False) -> dict:
    if COHORT_PATH.is_file() and not force:
        return json.loads(COHORT_PATH.read_text())

    by_source: dict[str, list[str]] = defaultdict(list)
    with open(CHARACTERS_PATH) as f:
        for line in f:
            row = json.loads(line)
            if row["sae_split"] == "validation":
                by_source[row["source"]].append(row["character_group"])

    selected_chars: list[str] = []
    for src in SOURCES:
        pool = sorted(
            by_source[src],
            key=lambda c: hashlib.sha256(f"sref_exp001_val|{c}".encode()).digest(),
        )
        selected_chars.extend(pool[:4])
    selected_set = set(selected_chars)

    audio_rows_by_char: dict[str, dict[str, dict]] = defaultdict(dict)
    with open(AUDIO_MANIFEST_PATH) as f:
        for line in f:
            row = json.loads(line)
            if row["character_group"] in selected_set:
                audio_rows_by_char[row["character_group"]][row["sample_id"]] = row

    tm_rows_by_char: dict[str, dict[str, dict]] = defaultdict(dict)
    with open(TRAINING_MANIFEST_PATH) as f:
        for line in f:
            row = json.loads(line)
            if row["character_group"] in selected_set:
                tm_rows_by_char[row["character_group"]][row["sample_id"]] = row

    characters = []
    for idx, char in enumerate(sorted(selected_chars)):
        arows = audio_rows_by_char[char]
        trows = tm_rows_by_char[char]
        common_ids = sorted(set(arows) & set(trows))
        # Prefer moderate-length clips (2-12s) closest to 5.0s for clean real-audio eval
        ordered = sorted(
            common_ids,
            key=lambda sid: (
                0 if 2.0 <= float(arows[sid]["duration_seconds"]) <= 12.0 else 1,
                abs(float(arows[sid]["duration_seconds"]) - 5.0),
                sid,
            ),
        )
        real_ids = ordered[:4]
        ref_ids = [sid for sid in ordered[4:]]
        # Accumulate ref latents ~15-20s (375-500 frames)
        chosen_ref_ids: list[str] = []
        acc_frames = 0
        for sid in ref_ids:
            chosen_ref_ids.append(sid)
            acc_frames += int(trows[sid]["num_frames"])
            if acc_frames >= 500:
                break
        if acc_frames < 375:
            # Should not happen since min total >120s, but just in case
            for sid in ref_ids[len(chosen_ref_ids) :]:
                chosen_ref_ids.append(sid)
                acc_frames += int(trows[sid]["num_frames"])
                if acc_frames >= 375:
                    break

        characters.append(
            {
                "seed_idx": idx,
                "character_group": char,
                "slug": _char_slug(char),
                "source": arows[real_ids[0]]["source"],
                "real_utts": [
                    {
                        "sample_id": sid,
                        "text": arows[sid]["text"],
                        "duration_seconds": float(arows[sid]["duration_seconds"]),
                        "audio_path": str(DATASET_ROOT / arows[sid]["audio_path"]),
                    }
                    for sid in real_ids
                ],
                "ref_latent_paths": [trows[sid]["latent_path"] for sid in chosen_ref_ids],
                "ref_total_frames_raw": acc_frames,
            }
        )

    cohort = {
        "split": "validation",
        "num_characters": len(characters),
        "characters": characters,
    }
    COHORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    COHORT_PATH.write_text(json.dumps(cohort, ensure_ascii=False, indent=2) + "\n")
    print(f"[cohort] Saved {len(characters)} validation characters to {COHORT_PATH}", flush=True)
    return cohort


def extract_and_fit_spaces(runtime: LoadedTTSRuntime, cohort: dict, *, force: bool = False) -> dict:
    SPACES_DIR.mkdir(parents=True, exist_ok=True)
    space_paths = {
        "L1": SPACES_DIR / "L1_k1_d64.npz",
        "L2": SPACES_DIR / "L2_k16_d64.npz",
        "L3": SPACES_DIR / "L3_k32_d64.npz",
    }
    val_k16_path = SPACES_DIR / "val_tokens_k16.npy"
    val_k32_path = SPACES_DIR / "val_tokens_k32.npy"
    pca_meta_path = SPACES_DIR / "pca_meta.json"

    if (
        not force
        and all(p.is_file() for p in space_paths.values())
        and val_k16_path.is_file()
        and val_k32_path.is_file()
        and pca_meta_path.is_file()
    ):
        print("[spaces] Reusing cached PCA spaces and validation tokens.", flush=True)
        return json.loads(pca_meta_path.read_text())

    # Load train utterances grouped by character (sae_split == "train" ONLY)
    train_by_char: dict[str, list[dict]] = defaultdict(list)
    with open(TRAINING_MANIFEST_PATH) as f:
        for line in f:
            row = json.loads(line)
            if row["sae_split"] == "train":
                train_by_char[row["character_group"]].append(row)

    train_chars = sorted(train_by_char.keys())
    print(f"[spaces] Extracting encoder states for {len(train_chars)} train chars...", flush=True)
    t0 = time.time()

    train_k1 = np.zeros((len(train_chars), 1, 768), dtype=np.float32)
    train_k16 = np.zeros((len(train_chars), 16, 768), dtype=np.float32)
    train_k32 = np.zeros((len(train_chars), 32, 768), dtype=np.float32)

    for i, char in enumerate(train_chars):
        rows = sorted(train_by_char[char], key=lambda r: r["sample_id"])
        latent = _load_concat_latent(
            [r["latent_path"] for r in rows],
            min_frames=625,
            max_frames=750,
        )
        ref_state, _ = encode_reference_latents(runtime.model, latent)
        train_k1[i] = _pool_speaker_tokens(ref_state, 1)
        train_k16[i] = _pool_speaker_tokens(ref_state, 16)
        train_k32[i] = _pool_speaker_tokens(ref_state, 32)
        if (i + 1) % 200 == 0 or (i + 1) == len(train_chars):
            print(f"[spaces]   train {i + 1}/{len(train_chars)} ({time.time() - t0:.1f}s)", flush=True)

    # Validation character pooled tokens (from their exact ~15-20s ref_latent_paths)
    val_chars = cohort["characters"]
    val_k16 = np.zeros((len(val_chars), 16, 768), dtype=np.float32)
    val_k32 = np.zeros((len(val_chars), 32, 768), dtype=np.float32)
    for i, cinfo in enumerate(val_chars):
        latent = _load_concat_latent(
            cinfo["ref_latent_paths"],
            min_frames=375,
            max_frames=500,
        )
        ref_state, _ = encode_reference_latents(runtime.model, latent)
        val_k16[i] = _pool_speaker_tokens(ref_state, 16)
        val_k32[i] = _pool_speaker_tokens(ref_state, 32)

    np.save(val_k16_path, val_k16)
    np.save(val_k32_path, val_k32)

    space_l1 = LinearSrefSpace.fit_pca(train_k1, num_components=64)
    space_l2 = LinearSrefSpace.fit_pca(train_k16, num_components=64)
    space_l3 = LinearSrefSpace.fit_pca(train_k32, num_components=64)

    space_l1.save_npz(space_paths["L1"])
    space_l2.save_npz(space_paths["L2"])
    space_l3.save_npz(space_paths["L3"])

    meta = {
        "num_train_chars": len(train_chars),
        "num_val_chars": len(val_chars),
        "num_components": 64,
        "spaces": {
            "L1_k1_d64": {
                "K": 1,
                "explained_variance_ratio": round(float(space_l1.explained_variance_ratio or 0.0), 4),
                "sd_top5": [round(float(x), 4) for x in space_l1.sd[:5]],
                "sd_last": round(float(space_l1.sd[-1]), 4),
            },
            "L2_k16_d64": {
                "K": 16,
                "explained_variance_ratio": round(float(space_l2.explained_variance_ratio or 0.0), 4),
                "sd_top5": [round(float(x), 4) for x in space_l2.sd[:5]],
                "sd_last": round(float(space_l2.sd[-1]), 4),
            },
            "L3_k32_d64": {
                "K": 32,
                "explained_variance_ratio": round(float(space_l3.explained_variance_ratio or 0.0), 4),
                "sd_top5": [round(float(x), 4) for x in space_l3.sd[:5]],
                "sd_last": round(float(space_l3.sd[-1]), 4),
            },
        },
    }
    pca_meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[spaces] Fitted PCA spaces: {meta['spaces']}", flush=True)
    return meta


def _run_synthesis_and_eval(
    condition_name: str,
    runtime: LoadedTTSRuntime,
    tasks: list[dict],
    *,
    num_seeds: int,
    num_texts: int,
    force: bool = False,
) -> dict:
    eval_dir = EVAL_DIR / condition_name
    metrics_path = eval_dir / "metrics.json"
    if metrics_path.is_file() and not force:
        print(f"[eval] Skipping cached {condition_name}", flush=True)
        return json.loads(metrics_path.read_text())

    cond_audio_dir = AUDIO_DIR / condition_name
    cond_audio_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    records: list[dict] = []
    synthesized_count = 0
    for task in tasks:
        wav_path = cond_audio_dir / task["filename"]
        if not wav_path.is_file() or force:
            wav, _info = synthesize_with_info(
                runtime.model,
                runtime.tokenizer,
                runtime.codec,
                task.get("speaker_tokens"),
                task["text"],
                caption_tokenizer=runtime.caption_tokenizer,
                seed=int(task["gen_seed"]),
                num_steps=32,
                cfg_scale_text=3.0,
                cfg_scale_speaker=5.0,
                cfg_scale_caption=0.0,
                cfg_guidance_mode="independent",
                max_seconds=12.0,
                ref_latent=task.get("ref_latent"),
                no_ref=bool(task.get("no_ref", False)),
            )
            save_wav(wav_path, wav.unsqueeze(0), runtime.codec.sample_rate)
            synthesized_count += 1
        records.append(
            {
                "seed_idx": task["seed_idx"],
                "seed_id": task["seed_id"],
                "text_idx": task["text_idx"],
                "text": task["text"],
                "wav_path": str(wav_path),
            }
        )
    print(
        f"[{condition_name}] Prepared {len(records)} utts "
        f"({synthesized_count} synthesized in {time.time() - t0:.1f}s); evaluating...",
        flush=True,
    )
    return evaluate_condition(
        condition_name,
        records,
        num_seeds=num_seeds,
        num_texts=num_texts,
        runtime=runtime,
        ecapa_tmp_dir=ECAPA_TMP_DIR,
        eval_dir=eval_dir,
        run_ecapa=True,
    )


def run_part_a(runtime: LoadedTTSRuntime, cohort: dict, *, force: bool = False) -> None:
    val_chars = cohort["characters"]

    # (a) Real Audio Baseline
    real_eval_dir = EVAL_DIR / "real_audio"
    if not (real_eval_dir / "metrics.json").is_file() or force:
        real_records = []
        for cinfo in val_chars:
            for t_idx, utt in enumerate(cinfo["real_utts"]):
                real_records.append(
                    {
                        "seed_idx": cinfo["seed_idx"],
                        "seed_id": cinfo["character_group"],
                        "text_idx": t_idx,
                        "text": utt["text"],
                        "wav_path": utt["audio_path"],
                    }
                )
        print("[real_audio] Evaluating 64 real utterances...", flush=True)
        evaluate_condition(
            "real_audio",
            real_records,
            num_seeds=len(val_chars),
            num_texts=4,
            runtime=runtime,
            ecapa_tmp_dir=ECAPA_TMP_DIR,
            eval_dir=real_eval_dir,
            run_ecapa=True,
        )

    # (b) Voice Cloning Ceiling (Full Ref)
    full_ref_tasks = []
    for cinfo in val_chars:
        ref_latent = _load_concat_latent(
            cinfo["ref_latent_paths"],
            min_frames=375,
            max_frames=500,
        )
        for t_idx, text in enumerate(EVAL_TEXTS):
            full_ref_tasks.append(
                {
                    "seed_idx": cinfo["seed_idx"],
                    "seed_id": cinfo["character_group"],
                    "text_idx": t_idx,
                    "text": text,
                    "gen_seed": generation_seed(cinfo["seed_idx"], t_idx),
                    "ref_latent": ref_latent,
                    "filename": f"seed_{cinfo['seed_idx']:02d}_{cinfo['slug']}_text_{t_idx}.wav",
                }
            )
    _run_synthesis_and_eval(
        "full_ref",
        runtime,
        full_ref_tasks,
        num_seeds=len(val_chars),
        num_texts=len(EVAL_TEXTS),
        force=force,
    )

    # (c) No-Ref Baseline
    no_ref_tasks = []
    for s_idx, sref_seed in enumerate(EVAL_SREF_SEEDS):
        for t_idx, text in enumerate(EVAL_TEXTS):
            no_ref_tasks.append(
                {
                    "seed_idx": s_idx,
                    "seed_id": sref_seed,
                    "text_idx": t_idx,
                    "text": text,
                    "gen_seed": generation_seed(s_idx, t_idx),
                    "no_ref": True,
                    "filename": f"seed_{sref_seed}_text_{t_idx}.wav",
                }
            )
    _run_synthesis_and_eval(
        "no_ref",
        runtime,
        no_ref_tasks,
        num_seeds=len(EVAL_SREF_SEEDS),
        num_texts=len(EVAL_TEXTS),
        force=force,
    )


def run_part_b(runtime: LoadedTTSRuntime, cohort: dict, *, force: bool = False) -> None:
    space_l1 = LinearSrefSpace.load_npz(SPACES_DIR / "L1_k1_d64.npz")
    space_l2 = LinearSrefSpace.load_npz(SPACES_DIR / "L2_k16_d64.npz")
    space_l3 = LinearSrefSpace.load_npz(SPACES_DIR / "L3_k32_d64.npz")
    val_k16 = np.load(SPACES_DIR / "val_tokens_k16.npy")
    val_k32 = np.load(SPACES_DIR / "val_tokens_k32.npy")

    sref_configs = [
        ("L1_k1_gauss_s1.0", space_l1, "gaussian", 1.0),
        ("L2_k16_gauss_s0.8", space_l2, "gaussian", 0.8),
        ("L2_k16_gauss_s1.0", space_l2, "gaussian", 1.0),
        ("L2_k16_gauss_s1.3", space_l2, "gaussian", 1.3),
        ("L2_k16_sphere_s0.8", space_l2, "hypersphere", 0.8),
        ("L2_k16_sphere_s1.0", space_l2, "hypersphere", 1.0),
        ("L2_k16_sphere_s1.3", space_l2, "hypersphere", 1.3),
        ("L3_k32_gauss_s1.0", space_l3, "gaussian", 1.0),
        ("L3_k32_sphere_s1.0", space_l3, "hypersphere", 1.0),
    ]

    for cond_name, space, sampling, strength in sref_configs:
        tasks = []
        for s_idx, sref_seed in enumerate(EVAL_SREF_SEEDS):
            tok = space.generate_tensor(sref_seed, strength=strength, sampling=sampling)
            for t_idx, text in enumerate(EVAL_TEXTS):
                tasks.append(
                    {
                        "seed_idx": s_idx,
                        "seed_id": sref_seed,
                        "text_idx": t_idx,
                        "text": text,
                        "gen_seed": generation_seed(s_idx, t_idx),
                        "speaker_tokens": tok,
                        "filename": f"seed_{sref_seed}_text_{t_idx}.wav",
                    }
                )
        _run_synthesis_and_eval(
            cond_name,
            runtime,
            tasks,
            num_seeds=len(EVAL_SREF_SEEDS),
            num_texts=len(EVAL_TEXTS),
            force=force,
        )

    # Diagnostic bottleneck conditions on validation characters
    val_chars = cohort["characters"]
    diag_specs = [
        ("diag_L2_k16_oracle", [val_k16[i] for i in range(len(val_chars))]),
        (
            "diag_L2_k16_pca64",
            [space_l2.project_and_reconstruct(val_k16[i]) for i in range(len(val_chars))],
        ),
        ("diag_L3_k32_oracle", [val_k32[i] for i in range(len(val_chars))]),
        (
            "diag_L3_k32_pca64",
            [space_l3.project_and_reconstruct(val_k32[i]) for i in range(len(val_chars))],
        ),
    ]
    for cond_name, token_list in diag_specs:
        tasks = []
        for cinfo in val_chars:
            s_idx = cinfo["seed_idx"]
            tok = torch.from_numpy(token_list[s_idx]).unsqueeze(0)
            for t_idx, text in enumerate(EVAL_TEXTS):
                tasks.append(
                    {
                        "seed_idx": s_idx,
                        "seed_id": cinfo["character_group"],
                        "text_idx": t_idx,
                        "text": text,
                        "gen_seed": generation_seed(s_idx, t_idx),
                        "speaker_tokens": tok,
                        "filename": f"seed_{s_idx:02d}_{cinfo['slug']}_text_{t_idx}.wav",
                    }
                )
        _run_synthesis_and_eval(
            cond_name,
            runtime,
            tasks,
            num_seeds=len(val_chars),
            num_texts=len(EVAL_TEXTS),
            force=force,
        )


def summarize_results() -> dict:
    order = [
        "real_audio",
        "full_ref",
        "no_ref",
        "L1_k1_gauss_s1.0",
        "L2_k16_gauss_s0.8",
        "L2_k16_gauss_s1.0",
        "L2_k16_gauss_s1.3",
        "L2_k16_sphere_s0.8",
        "L2_k16_sphere_s1.0",
        "L2_k16_sphere_s1.3",
        "L3_k32_gauss_s1.0",
        "L3_k32_sphere_s1.0",
        "diag_L2_k16_oracle",
        "diag_L2_k16_pca64",
        "diag_L3_k32_oracle",
        "diag_L3_k32_pca64",
    ]
    conditions: dict[str, dict] = {}
    for name in order:
        mpath = EVAL_DIR / name / "metrics.json"
        if mpath.is_file():
            m = json.loads(mpath.read_text())
            # Strip per-utterance list in results.json summary to keep git JSON concise
            conditions[name] = {
                "health": m["health"],
                "f0": m["f0"],
                "refiner": m["refiner"],
                "ecapa": m["ecapa"],
                "ecapa_error": m.get("ecapa_error"),
            }

    pca_meta = json.loads((SPACES_DIR / "pca_meta.json").read_text()) if (SPACES_DIR / "pca_meta.json").is_file() else None
    cohort = json.loads(COHORT_PATH.read_text()) if COHORT_PATH.is_file() else None

    summary = {
        "eval_texts": list(EVAL_TEXTS),
        "eval_sref_seeds": list(EVAL_SREF_SEEDS),
        "pca_meta": pca_meta,
        "validation_cohort": [
            {"seed_idx": c["seed_idx"], "character_group": c["character_group"], "source": c["source"]}
            for c in cohort["characters"]
        ]
        if cohort
        else None,
        "conditions": conditions,
    }
    RESULTS_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"[summary] Wrote {RESULTS_PATH}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["all", "spaces", "part_a", "part_b", "summarize"],
        default="all",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cohort = build_validation_cohort(force=args.force and args.stage in ("all", "spaces"))
    if args.stage == "summarize":
        summarize_results()
        return

    runtime = load_tts_runtime()
    if args.stage in ("all", "spaces"):
        extract_and_fit_spaces(runtime, cohort, force=args.force)
    if args.stage in ("all", "part_a"):
        run_part_a(runtime, cohort, force=args.force)
    if args.stage in ("all", "part_b"):
        run_part_b(runtime, cohort, force=args.force)
    summarize_results()


if __name__ == "__main__":
    main()
