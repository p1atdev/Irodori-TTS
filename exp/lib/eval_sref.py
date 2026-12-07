"""Standardized evaluation suite for sref speaker consistency, diversity, F0, and health."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .paths import ECAPA_MODEL_DIR, PROJECT_ROOT, UV_CACHE_DIR
from .tts import LoadedTTSRuntime, extract_refiner_mean_vector

EVAL_TEXTS: tuple[str, ...] = (
    "おはようございます。今日も一日、よろしくお願いいたします。",
    "えっ、本当にそんなこと言ったの？信じられないよ！",
    "このシステムは、指定された番号に応じて声の特徴を変化させ、自然な日本語を読み上げます。",
    "明日の午後から雨が降る予報ですが、傘は持っていったほうがいいでしょうか？",
)

EVAL_SREF_SEEDS: tuple[int, ...] = (
    42,
    123,
    256,
    512,
    777,
    1024,
    1337,
    2025,
    3141,
    4096,
    5555,
    6789,
    7777,
    8192,
    9001,
    9999,
)

F0_BANDS: tuple[tuple[str, float, float], ...] = (
    ("<160Hz", 0.0, 160.0),
    ("160-220Hz", 160.0, 220.0),
    ("220-280Hz", 220.0, 280.0),
    (">280Hz", 280.0, 10000.0),
)


def generation_seed(seed_idx: int, text_idx: int) -> int:
    """Deterministic per-(seed_idx, text_idx) diffusion noise seed."""
    return 10000 + int(seed_idx) * 100 + int(text_idx)


def compute_audio_health_and_f0(audio_path: Path | str, text: str) -> dict:
    """Measure audio health flags and voiced F0 statistics for a single utterance."""
    wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)
    n_samples = int(mono.shape[0])
    duration_sec = float(n_samples / max(1, int(sr)))
    n_chars = max(1, len(str(text).strip()))
    sec_per_char = duration_sec / float(n_chars)

    is_finite = bool(n_samples > 0 and np.isfinite(mono).all())
    if not is_finite:
        return {
            "is_finite": False,
            "duration_sec": duration_sec,
            "sec_per_char": sec_per_char,
            "rms": 0.0,
            "peak_abs": 0.0,
            "voiced_fraction": 0.0,
            "voiced_f0_values": [],
            "f0_median_hz": float("nan"),
            "failures": ["non_finite"],
            "healthy": False,
        }

    rms = float(np.sqrt(np.mean(np.square(mono))))
    peak_abs = float(np.max(np.abs(mono)))
    clipped_frac = float(np.mean(np.abs(mono) >= 0.995))

    mono_16k = (
        mono
        if int(sr) == 16000
        else librosa.resample(mono, orig_sr=int(sr), target_sr=16000)
    )
    if mono_16k.shape[0] < 2048:
        mono_16k = np.pad(mono_16k, (0, 2048 - mono_16k.shape[0]))
    f0 = librosa.yin(
        mono_16k, fmin=60.0, fmax=580.0, sr=16000, frame_length=2048, hop_length=512
    )
    frame_rms = librosa.feature.rms(y=mono_16k, frame_length=2048, hop_length=512)[0]
    min_len = min(len(f0), len(frame_rms))
    f0 = f0[:min_len]
    frame_rms = frame_rms[:min_len]

    voiced_mask = (
        np.isfinite(f0)
        & (f0 >= 65.0)
        & (f0 <= 560.0)
        & (frame_rms > 0.01)
    )
    voiced_f0 = f0[voiced_mask]
    voiced_fraction = float(np.mean(voiced_mask)) if len(f0) > 0 else 0.0
    f0_median = float(np.median(voiced_f0)) if voiced_f0.size >= 3 else float("nan")

    failures: list[str] = []
    if rms < 0.005:
        failures.append("silent")
    if peak_abs > 1.05 or clipped_frac > 0.005:
        failures.append("clipped")
    if duration_sec < 0.5 or sec_per_char < 0.06 or sec_per_char > 0.55:
        failures.append("bad_duration")
    if voiced_fraction < 0.15:
        failures.append("low_voiced")

    return {
        "is_finite": True,
        "duration_sec": round(duration_sec, 4),
        "sec_per_char": round(sec_per_char, 4),
        "rms": round(rms, 5),
        "peak_abs": round(peak_abs, 5),
        "voiced_fraction": round(voiced_fraction, 4),
        "voiced_f0_values": voiced_f0.astype(np.float32),
        "f0_median_hz": f0_median,
        "failures": failures,
        "healthy": len(failures) == 0,
    }


def compute_speaker_metrics(
    embeddings: np.ndarray,
    valid: np.ndarray,
    num_seeds: int,
    num_texts: int,
) -> dict:
    """Compute consistency, diversity, gap, and retrieval metrics on (M*N, D) L2-normed embeddings."""
    expected = num_seeds * num_texts
    if embeddings.shape[0] != expected or valid.shape[0] != expected:
        raise ValueError(
            f"Expected {expected} embeddings ({num_seeds}x{num_texts}), got {embeddings.shape[0]}"
        )

    emb_grid = embeddings.reshape(num_seeds, num_texts, -1)
    val_grid = valid.reshape(num_seeds, num_texts)

    # 1. Same-seed consistency (all pairs within each seed; always different texts)
    same_pairs: list[float] = []
    # 1b. Cross-seed utterance-level similarity (unbiased counterpart to same_pairs)
    cross_utt_pairs: list[float] = []
    cross_utt_diff_text_pairs: list[float] = []
    for i in range(num_seeds):
        for a in range(num_texts):
            if not val_grid[i, a]:
                continue
            for b in range(a + 1, num_texts):
                if not val_grid[i, b]:
                    continue
                same_pairs.append(float(np.dot(emb_grid[i, a], emb_grid[i, b])))
            for j in range(i + 1, num_seeds):
                for b in range(num_texts):
                    if not val_grid[j, b]:
                        continue
                    sim_u = float(np.dot(emb_grid[i, a], emb_grid[j, b]))
                    cross_utt_pairs.append(sim_u)
                    if a != b:
                        cross_utt_diff_text_pairs.append(sim_u)

    # 2. Seed-level mean embeddings -> cross-seed diversity
    seed_means: list[np.ndarray] = []
    seed_mean_valid: list[bool] = []
    for i in range(num_seeds):
        vecs = emb_grid[i][val_grid[i]]
        if vecs.shape[0] == 0:
            seed_means.append(np.zeros(embeddings.shape[1], dtype=np.float32))
            seed_mean_valid.append(False)
        else:
            m = vecs.mean(axis=0)
            norm = float(np.linalg.norm(m))
            seed_means.append(m / max(norm, 1e-8))
            seed_mean_valid.append(norm > 1e-8)

    seed_mat = np.stack(seed_means, axis=0)
    cross_pairs: list[float] = []
    nn_sims: list[float] = []
    for i in range(num_seeds):
        if not seed_mean_valid[i]:
            continue
        row_sims: list[float] = []
        for j in range(num_seeds):
            if i == j or not seed_mean_valid[j]:
                continue
            sim = float(np.dot(seed_mat[i], seed_mat[j]))
            row_sims.append(sim)
            if j > i:
                cross_pairs.append(sim)
        if row_sims:
            nn_sims.append(max(row_sims))

    # 3. Retrieval Top-1 / Top-3
    # (a) Leave-one-text-out seed prototype retrieval (64 queries vs 16 seed prototypes from other texts)
    proto_top1 = 0
    proto_top3 = 0
    proto_total = 0
    # (b) Utterance-to-all-other-utterances retrieval (64 queries vs 63 other utterances)
    utt_top1 = 0
    utt_top3 = 0
    utt_total = 0

    flat_emb = embeddings
    flat_valid = valid
    flat_seed = np.repeat(np.arange(num_seeds), num_texts)

    for i in range(num_seeds):
        for t in range(num_texts):
            if not val_grid[i, t]:
                continue
            q = emb_grid[i, t]

            # (a) Seed prototype excluding text t
            cand_vecs = []
            cand_seeds = []
            for j in range(num_seeds):
                others = [emb_grid[j, tp] for tp in range(num_texts) if tp != t and val_grid[j, tp]]
                if not others:
                    continue
                m = np.mean(others, axis=0)
                nrm = float(np.linalg.norm(m))
                if nrm > 1e-8:
                    cand_vecs.append(m / nrm)
                    cand_seeds.append(j)
            if cand_vecs and i in cand_seeds:
                sims = np.stack(cand_vecs, axis=0) @ q
                order = np.argsort(-sims)
                ranked_seeds = [cand_seeds[idx] for idx in order]
                if ranked_seeds[0] == i:
                    proto_top1 += 1
                if i in ranked_seeds[:3]:
                    proto_top3 += 1
                proto_total += 1

            # (b) Utterance-to-other-utterances
            q_flat_idx = i * num_texts + t
            mask = flat_valid.copy()
            mask[q_flat_idx] = False
            cand_indices = np.where(mask)[0]
            if cand_indices.size > 0:
                sims_utt = flat_emb[cand_indices] @ q
                order_utt = np.argsort(-sims_utt)
                top_seeds = flat_seed[cand_indices[order_utt[:3]]]
                if int(top_seeds[0]) == i:
                    utt_top1 += 1
                if i in set(int(s) for s in top_seeds):
                    utt_top3 += 1
                utt_total += 1

    same_mean = float(np.mean(same_pairs)) if same_pairs else float("nan")
    cross_mean = float(np.mean(cross_pairs)) if cross_pairs else float("nan")
    cross_utt_mean = float(np.mean(cross_utt_pairs)) if cross_utt_pairs else float("nan")
    cross_utt_diff_text_mean = (
        float(np.mean(cross_utt_diff_text_pairs)) if cross_utt_diff_text_pairs else float("nan")
    )
    gap = (
        float(same_mean - cross_mean)
        if np.isfinite(same_mean) and np.isfinite(cross_mean)
        else float("nan")
    )
    utt_gap = (
        float(same_mean - cross_utt_diff_text_mean)
        if np.isfinite(same_mean) and np.isfinite(cross_utt_diff_text_mean)
        else float("nan")
    )

    return {
        "valid_utterances": int(valid.sum()),
        "total_utterances": int(expected),
        "same_seed_cos_mean": round(same_mean, 4) if np.isfinite(same_mean) else None,
        "same_seed_cos_std": round(float(np.std(same_pairs)), 4) if same_pairs else None,
        "same_seed_cos_min": round(float(np.min(same_pairs)), 4) if same_pairs else None,
        "cross_utt_cos_mean": round(cross_utt_mean, 4) if np.isfinite(cross_utt_mean) else None,
        "cross_utt_diff_text_cos_mean": (
            round(cross_utt_diff_text_mean, 4) if np.isfinite(cross_utt_diff_text_mean) else None
        ),
        "utt_consistency_diversity_gap": round(utt_gap, 4) if np.isfinite(utt_gap) else None,
        "cross_seed_cos_mean": round(cross_mean, 4) if np.isfinite(cross_mean) else None,
        "cross_seed_proto_cos_mean": round(cross_mean, 4) if np.isfinite(cross_mean) else None,
        "cross_seed_cos_max": round(float(np.max(cross_pairs)), 4) if cross_pairs else None,
        "cross_seed_cos_p95": round(float(np.percentile(cross_pairs, 95)), 4)
        if cross_pairs
        else None,
        "cross_seed_nn_cos_mean": round(float(np.mean(nn_sims)), 4) if nn_sims else None,
        "consistency_diversity_gap": round(gap, 4) if np.isfinite(gap) else None,
        "retrieval_seed_proto_top1": round(proto_top1 / proto_total, 4) if proto_total else None,
        "retrieval_seed_proto_top3": round(proto_top3 / proto_total, 4) if proto_total else None,
        "retrieval_utt_top1": round(utt_top1 / utt_total, 4) if utt_total else None,
        "retrieval_utt_top3": round(utt_top3 / utt_total, 4) if utt_total else None,
    }


def extract_ecapa_embeddings(
    paths: list[Path],
    *,
    tmp_dir: Path,
    cache_npz: Path | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """Run offline SpeechBrain ECAPA-TDNN worker in a uv subprocess."""
    if cache_npz is not None and cache_npz.is_file():
        data = np.load(cache_npz, allow_pickle=True)
        if len(data["paths"]) == len(paths) and list(data["paths"]) == [str(p) for p in paths]:
            return data["embeddings"], data["valid"], None

    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_dir) as td:
        td_path = Path(td)
        in_json = td_path / "paths.json"
        out_npz = cache_npz if cache_npz is not None else (td_path / "ecapa.npz")
        in_json.write_text(json.dumps([str(p) for p in paths], ensure_ascii=False))

        env = os.environ.copy()
        env["UV_CACHE_DIR"] = str(UV_CACHE_DIR)
        cmd = [
            "uv",
            "run",
            "--offline",
            "--with",
            "speechbrain",
            "python",
            "-m",
            "exp.lib.ecapa_worker",
            "--input-json",
            str(in_json),
            "--output-npz",
            str(out_npz),
            "--model-dir",
            str(ECAPA_MODEL_DIR),
            "--tmp-dir",
            str(tmp_dir),
            "--device",
            "cpu",
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(PROJECT_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            _ = proc
            data = np.load(out_npz, allow_pickle=True)
            errs = list(data["errors"])
            err_msg = f"{len(errs)} utterance ECAPA errors: {errs[:3]}" if errs else None
            return data["embeddings"], data["valid"], err_msg
        except Exception as exc:
            stderr = getattr(exc, "stderr", "")
            msg = f"ECAPA offline subprocess failed: {exc}\n{stderr}"
            print(f"[eval_sref] WARNING: {msg}", file=sys.stderr, flush=True)
            return None, None, msg


def extract_refiner_embeddings(
    runtime: LoadedTTSRuntime,
    paths: list[Path],
    *,
    cache_npz: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 768-d L2-normalized ReferenceLatentEncoder masked mean vectors."""
    if cache_npz is not None and cache_npz.is_file():
        data = np.load(cache_npz, allow_pickle=True)
        if len(data["paths"]) == len(paths) and list(data["paths"]) == [str(p) for p in paths]:
            return data["embeddings"], data["valid"]

    speaker_dim = int(runtime.model_cfg.speaker_dim)
    embs = np.zeros((len(paths), speaker_dim), dtype=np.float32)
    valid = np.zeros((len(paths),), dtype=bool)
    for idx, path in enumerate(paths):
        try:
            vec = extract_refiner_mean_vector(runtime.model, runtime.codec, path)
            arr = vec.numpy()
            if np.isfinite(arr).all() and np.linalg.norm(arr) > 1e-8:
                embs[idx] = arr
                valid[idx] = True
        except Exception as exc:
            print(f"[eval_sref] Refiner embed error for {path}: {exc}", file=sys.stderr, flush=True)

    if cache_npz is not None:
        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_npz,
            embeddings=embs,
            valid=valid,
            paths=np.array([str(p) for p in paths], dtype=object),
        )
    return embs, valid


def evaluate_condition(
    condition_name: str,
    records: list[dict],
    *,
    num_seeds: int,
    num_texts: int,
    runtime: LoadedTTSRuntime | None,
    ecapa_tmp_dir: Path,
    eval_dir: Path,
    run_ecapa: bool = True,
) -> dict:
    """Run health, F0, Refiner, and ECAPA evaluation on ordered (num_seeds * num_texts) records."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    expected = num_seeds * num_texts
    if len(records) != expected:
        raise ValueError(f"Expected {expected} records for {condition_name}, got {len(records)}")

    ordered = sorted(records, key=lambda r: (int(r["seed_idx"]), int(r["text_idx"])))
    paths = [Path(r["wav_path"]) for r in ordered]

    # 1. Health & F0
    health_items = []
    seed_f0_pools: list[list[np.ndarray]] = [[] for _ in range(num_seeds)]
    failure_counts: dict[str, int] = {
        "non_finite": 0,
        "silent": 0,
        "clipped": 0,
        "bad_duration": 0,
        "low_voiced": 0,
    }
    unhealthy = 0
    durations = []
    spcs = []
    voiced_fracs = []

    for rec in ordered:
        h = compute_audio_health_and_f0(rec["wav_path"], rec["text"])
        vals = h.pop("voiced_f0_values")
        if isinstance(vals, np.ndarray) and vals.size > 0:
            seed_f0_pools[int(rec["seed_idx"])].append(vals)
        if not h["healthy"]:
            unhealthy += 1
        for f in h["failures"]:
            failure_counts[f] = failure_counts.get(f, 0) + 1
        durations.append(h["duration_sec"])
        spcs.append(h["sec_per_char"])
        voiced_fracs.append(h["voiced_fraction"])
        health_items.append(
            {
                "seed_idx": rec["seed_idx"],
                "seed_id": rec["seed_id"],
                "text_idx": rec["text_idx"],
                "wav_path": str(rec["wav_path"]),
                **{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in h.items()},
            }
        )

    seed_medians: list[float] = []
    band_counts = {name: 0 for name, _, _ in F0_BANDS}
    for pool in seed_f0_pools:
        if not pool:
            continue
        merged = np.concatenate(pool, axis=0)
        if merged.size < 5:
            continue
        med = float(np.median(merged))
        seed_medians.append(med)
        for name, lo, hi in F0_BANDS:
            if lo <= med < hi:
                band_counts[name] += 1
                break

    n_f0_seeds = len(seed_medians)
    f0_summary = {
        "valid_f0_seeds": n_f0_seeds,
        "f0_median_hz": round(float(np.median(seed_medians)), 1) if n_f0_seeds else None,
        "f0_iqr_hz": round(
            float(np.percentile(seed_medians, 75) - np.percentile(seed_medians, 25)), 1
        )
        if n_f0_seeds
        else None,
        "f0_min_hz": round(float(np.min(seed_medians)), 1) if n_f0_seeds else None,
        "f0_max_hz": round(float(np.max(seed_medians)), 1) if n_f0_seeds else None,
        "f0_band_ratios": {
            name: round(band_counts[name] / n_f0_seeds, 4) if n_f0_seeds else 0.0
            for name, _, _ in F0_BANDS
        },
        "per_seed_f0_hz": [round(x, 1) for x in seed_medians],
    }

    health_summary = {
        "total_utterances": expected,
        "unhealthy_count": unhealthy,
        "failure_rate": round(unhealthy / expected, 4),
        "failure_counts": failure_counts,
        "mean_duration_sec": round(float(np.mean(durations)), 3),
        "mean_sec_per_char": round(float(np.mean(spcs)), 4),
        "mean_voiced_fraction": round(float(np.mean(voiced_fracs)), 4),
    }

    # 2. Refiner 768-d
    refiner_metrics = None
    if runtime is not None:
        ref_embs, ref_valid = extract_refiner_embeddings(
            runtime, paths, cache_npz=eval_dir / "refiner_embeddings.npz"
        )
        refiner_metrics = compute_speaker_metrics(ref_embs, ref_valid, num_seeds, num_texts)

    # 3. ECAPA 192-d
    ecapa_metrics = None
    ecapa_error = None
    if run_ecapa:
        ec_embs, ec_valid, ecapa_error = extract_ecapa_embeddings(
            paths, tmp_dir=ecapa_tmp_dir, cache_npz=eval_dir / "ecapa_embeddings.npz"
        )
        if ec_embs is not None and ec_valid is not None:
            ecapa_metrics = compute_speaker_metrics(ec_embs, ec_valid, num_seeds, num_texts)

    report = {
        "condition": condition_name,
        "num_seeds": num_seeds,
        "num_texts": num_texts,
        "health": health_summary,
        "f0": f0_summary,
        "refiner": refiner_metrics,
        "ecapa": ecapa_metrics,
        "ecapa_error": ecapa_error,
        "utterances": health_items,
    }
    (eval_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report
