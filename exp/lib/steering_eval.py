"""Clean, bug-free multi-text / multi-seed causal steering evaluation harness."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import librosa
import numpy as np
import torch
from scipy.stats import spearmanr

from .synthesis import acoustic_summary, save_wav, synthesize_from_tokens

DEFAULT_STEERING_TEXTS = (
    "今日はよく晴れていますね。準備ができたら、一緒に出かけましょう。",
    "少し風が冷たくなってきました。温かい飲み物でも買って帰りませんか。",
)
DEFAULT_STEERING_SEEDS = (42, 123)
DEFAULT_ALPHAS = (-1.0, 0.0, 1.0, 2.0, 3.0)


def speech_health(wav: np.ndarray, sr: int) -> dict[str, float]:
    """Basic waveform integrity metrics: voiced ratio, silence ratio, peak."""
    wav = wav.astype(np.float32)
    f0 = librosa.yin(wav, fmin=60.0, fmax=580.0, sr=sr)
    voiced_ratio = float(np.mean(np.isfinite(f0) & (f0 > 65.0) & (f0 < 560.0)))
    rms_frames = librosa.feature.rms(y=wav)[0]
    silence_ratio = float(np.mean(rms_frames < 0.01))
    peak = float(np.max(np.abs(wav)))
    return {
        "voiced_ratio": round(voiced_ratio, 3),
        "silence_ratio": round(silence_ratio, 3),
        "peak": round(peak, 4),
    }


def compute_residual_centroid(log_f0: float, centroid_hz: float, slope: float, intercept: float) -> float:
    return float(centroid_hz - (slope * log_f0 + intercept))


def evaluate_steering_axis(
    *,
    teacher,
    tokenizer,
    codec,
    decode_fn: Callable[[torch.Tensor], torch.Tensor],
    anchor_names: list[str],
    anchor_z: torch.Tensor,
    feature_idx: int,
    unit_strength: float,
    target_metric: str,
    expected_sign: int,
    f0_centroid_fit: tuple[float, float],
    out_dir: Path,
    axis_name: str,
    texts: tuple[str, ...] = DEFAULT_STEERING_TEXTS,
    seeds: tuple[int, ...] = DEFAULT_STEERING_SEEDS,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
) -> dict:
    """Evaluate strictly additive causal steering around `z_base` (no zeroing discontinuity).

    For every `(anchor, text, seed)`, fixes frame length from `alpha=0.0` (exact `z_base`),
    sweeps `z_mod[f] = clamp_min(z_base[f] + alpha * unit_strength, 0.0)`, and measures:
      - target-axis monotonicity (`signed_spearman`) and `delta@+2x`
      - cross-axis leakage (`|ΔF0|` in semitones when steering brightness, `|Δres_centroid|` when steering F0)
      - waveform health (voiced/silence ratio)
    """
    slope, intercept = f0_centroid_fit
    cases = []
    all_rhos, all_d2, all_leak_f0, all_leak_res_c = [], [], [], []

    for a_i, char in enumerate(anchor_names):
        slug = char.split(":")[-1]
        z_base = anchor_z[a_i]
        renders = []

        # Aggregate per-alpha values averaged across (text, seed)
        vals_by_alpha: dict[float, dict[str, list[float]]] = {
            a: {"f0_hz": [], "log_f0": [], "centroid_hz": [], "residual_centroid": [], "voiced_ratio": []}
            for a in alphas
        }

        for t_idx, text in enumerate(texts):
            for seed in seeds:
                # Render alpha=0.0 first to determine fixed_frames for this (anchor, text, seed)
                base_wav, sr, fixed_frames = synthesize_from_tokens(
                    teacher, tokenizer, codec, decode_fn(z_base), text, seed=seed, steps=32, cfg_scale=3.0
                )
                for alpha in alphas:
                    if alpha == 0.0:
                        wav = base_wav
                    else:
                        z_mod = z_base.clone()
                        z_mod[feature_idx] = torch.clamp(z_mod[feature_idx] + alpha * unit_strength, min=0.0)
                        wav, sr, _ = synthesize_from_tokens(
                            teacher,
                            tokenizer,
                            codec,
                            decode_fn(z_mod),
                            text,
                            seed=seed,
                            steps=32,
                            cfg_scale=3.0,
                            fixed_frames=fixed_frames,
                        )
                    wav_path = out_dir / slug / f"{axis_name}_t{t_idx}_s{seed}_a{alpha:+.1f}.wav"
                    save_wav(wav_path, wav, sr)
                    ac = acoustic_summary(wav, sr)
                    hl = speech_health(wav, sr)
                    f0_hz = ac["f0_median_hz"]
                    log_f0 = math.log2(f0_hz) if (f0_hz is not None and f0_hz > 0) else None
                    res_c = (
                        compute_residual_centroid(log_f0, ac["spectral_centroid_hz"], slope, intercept)
                        if log_f0 is not None
                        else None
                    )
                    if f0_hz is not None:
                        vals_by_alpha[alpha]["f0_hz"].append(f0_hz)
                        vals_by_alpha[alpha]["log_f0"].append(log_f0)
                    vals_by_alpha[alpha]["centroid_hz"].append(ac["spectral_centroid_hz"])
                    if res_c is not None:
                        vals_by_alpha[alpha]["residual_centroid"].append(res_c)
                    vals_by_alpha[alpha]["voiced_ratio"].append(hl["voiced_ratio"])

                    renders.append(
                        {
                            "text_idx": t_idx,
                            "seed": seed,
                            "alpha": alpha,
                            "wav": str(wav_path),
                            "f0_median_hz": f0_hz,
                            "spectral_centroid_hz": ac["spectral_centroid_hz"],
                            "residual_centroid_hz": round(res_c, 1) if res_c is not None else None,
                            "health": hl,
                        }
                    )

        # Compute mean curve across (text, seed) for each alpha
        curve = {}
        for alpha in alphas:
            vb = vals_by_alpha[alpha]
            curve[f"{alpha:+.1f}"] = {
                "f0_hz": round(float(np.mean(vb["f0_hz"])), 2) if vb["f0_hz"] else None,
                "centroid_hz": round(float(np.mean(vb["centroid_hz"])), 1),
                "residual_centroid_hz": round(float(np.mean(vb["residual_centroid"])), 1)
                if vb["residual_centroid"]
                else None,
                "voiced_ratio": round(float(np.mean(vb["voiced_ratio"])), 3),
            }

        # Evaluate target monotonicity over non-negative alphas (0, +1, +2, +3) so inactive features (z_base=0)
        # aren't penalized by alpha=-1 clamping to 0.
        pos_alphas = [a for a in alphas if a >= 0.0]
        target_series = [curve[f"{a:+.1f}"][target_metric] for a in pos_alphas]
        if all(v is not None and math.isfinite(v) for v in target_series):
            rho, _ = spearmanr(pos_alphas, target_series)
            signed_rho = float(rho * expected_sign) if np.isfinite(rho) else 0.0
            v0, v2 = curve["+0.0"][target_metric], curve["+2.0"][target_metric]
            if target_metric == "f0_hz":
                d2 = float(12.0 * math.log2(v2 / v0) * expected_sign)
            else:
                d2 = float((v2 - v0) * expected_sign)
            all_rhos.append(signed_rho)
            all_d2.append(d2)
        else:
            signed_rho, d2 = None, None

        # Cross-axis leakage between alpha=0.0 and alpha=+2.0
        f0_0, f0_2 = curve["+0.0"]["f0_hz"], curve["+2.0"]["f0_hz"]
        rc_0, rc_2 = curve["+0.0"]["residual_centroid_hz"], curve["+2.0"]["residual_centroid_hz"]
        leak_f0 = abs(12.0 * math.log2(f0_2 / f0_0)) if (f0_0 and f0_2) else None
        leak_rc = abs(rc_2 - rc_0) if (rc_0 is not None and rc_2 is not None) else None
        if leak_f0 is not None:
            all_leak_f0.append(leak_f0)
        if leak_rc is not None:
            all_leak_res_c.append(leak_rc)

        cases.append(
            {
                "character": char,
                "base_active_value": round(float(z_base[feature_idx].item()), 4),
                "signed_spearman_pos": round(signed_rho, 4) if signed_rho is not None else None,
                "expected_dir_delta_2x": round(d2, 2) if d2 is not None else None,
                "abs_f0_shift_2x_st": round(leak_f0, 2) if leak_f0 is not None else None,
                "abs_res_centroid_shift_2x_hz": round(leak_rc, 1) if leak_rc is not None else None,
                "curve": curve,
                "renders": renders,
            }
        )

    return {
        "feature": feature_idx,
        "unit_strength": round(float(unit_strength), 4),
        "target_metric": target_metric,
        "unit": "semitones" if target_metric == "f0_hz" else "Hz",
        "mean_signed_spearman_pos": round(float(np.mean(all_rhos)), 4) if all_rhos else None,
        "mean_expected_dir_delta_2x": round(float(np.mean(all_d2)), 2) if all_d2 else None,
        "mean_abs_f0_shift_2x_st": round(float(np.mean(all_leak_f0)), 2) if all_leak_f0 else None,
        "mean_abs_res_centroid_shift_2x_hz": round(float(np.mean(all_leak_res_c)), 1) if all_leak_res_c else None,
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Voiced-only orthogonalized 4-axis acoustics & Signed Bipolar Pair Steering
# ---------------------------------------------------------------------------

CONCEPT_NAMES = ("pitch", "voiced_brightness", "voiced_breathiness", "pitch_expressiveness")


def extract_voiced_acoustics(wav: np.ndarray, sr: int) -> dict[str, float]:
    """Extract frame-aligned voiced-only acoustic descriptors (no sibilant/silence contamination)."""
    mono = wav.astype(np.float32)
    if sr != 24000:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=24000)
        sr = 24000
    n_fft, hop = 2048, 512
    f0 = librosa.yin(mono, fmin=60.0, fmax=580.0, sr=sr, frame_length=n_fft, hop_length=hop)
    cent = librosa.feature.spectral_centroid(y=mono, sr=sr, n_fft=n_fft, hop_length=hop)[0]
    flat = librosa.feature.spectral_flatness(y=mono, n_fft=n_fft, hop_length=hop)[0]
    rms = librosa.feature.rms(y=mono, frame_length=n_fft, hop_length=hop)[0]
    n = min(len(f0), len(cent), len(flat), len(rms))
    f0, cent, flat, rms = f0[:n], cent[:n], flat[:n], rms[:n]

    rms_thr = max(0.005, float(np.max(rms)) * 0.05) if n > 0 else 0.005
    voiced = np.isfinite(f0) & (f0 > 65.0) & (f0 < 560.0) & (rms > rms_thr)
    if int(voiced.sum()) < 5:
        return {
            "f0_hz": float("nan"),
            "log_f0": float("nan"),
            "voiced_centroid_hz": float("nan"),
            "voiced_log_flatness": float("nan"),
            "f0_iqr_st": float("nan"),
            "voiced_ratio": round(float(np.mean(voiced)) if n > 0 else 0.0, 3),
        }
    v_f0 = f0[voiced]
    med_f0 = float(np.median(v_f0))
    p25, p75 = float(np.percentile(v_f0, 25)), float(np.percentile(v_f0, 75))
    iqr_st = float(12.0 * math.log2(max(p75, 1.0) / max(p25, 1.0)))
    return {
        "f0_hz": med_f0,
        "log_f0": float(math.log2(med_f0)),
        "voiced_centroid_hz": float(np.median(cent[voiced])),
        "voiced_log_flatness": float(math.log10(max(float(np.median(flat[voiced])), 1e-6))),
        "f0_iqr_st": iqr_st,
        "voiced_ratio": round(float(np.mean(voiced)), 3),
    }


def _weighted_ols(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    sw = np.sqrt(np.clip(w, 1e-8, None))
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return beta


def fit_orthogonal_concepts(raw_rows: list[dict[str, float]], weights: np.ndarray) -> dict:
    """Fit band-balanced sequential orthogonalization and weighted Z-score stats for 4 axes."""
    w = np.asarray(weights, dtype=np.float64)
    log_f0 = np.array([r["log_f0"] for r in raw_rows], dtype=np.float64)
    v_cent = np.array([r["voiced_centroid_hz"] for r in raw_rows], dtype=np.float64)
    v_flat = np.array([r["voiced_log_flatness"] for r in raw_rows], dtype=np.float64)
    iqr_st = np.array([r["f0_iqr_st"] for r in raw_rows], dtype=np.float64)

    # 1. Brightness ~ quadratic(log_f0)
    m_b = np.isfinite(log_f0) & np.isfinite(v_cent)
    X_b = np.stack([np.ones(m_b.sum()), log_f0[m_b], log_f0[m_b] ** 2], axis=1)
    beta_bright = _weighted_ols(X_b, v_cent[m_b], w[m_b])
    res_bright = v_cent - (beta_bright[0] + beta_bright[1] * log_f0 + beta_bright[2] * (log_f0**2))

    # 2. Breathiness ~ linear(1, log_f0, log_f0^2, res_bright)
    m_r = np.isfinite(log_f0) & np.isfinite(res_bright) & np.isfinite(v_flat)
    X_r = np.stack([np.ones(m_r.sum()), log_f0[m_r], log_f0[m_r] ** 2, res_bright[m_r]], axis=1)
    beta_breath = _weighted_ols(X_r, v_flat[m_r], w[m_r])
    res_breath = v_flat - (
        beta_breath[0]
        + beta_breath[1] * log_f0
        + beta_breath[2] * (log_f0**2)
        + beta_breath[3] * res_bright
    )

    # 3. Expressiveness (semitones IQR) ~ linear(1, log_f0)
    m_e = np.isfinite(log_f0) & np.isfinite(iqr_st)
    X_e = np.stack([np.ones(m_e.sum()), log_f0[m_e]], axis=1)
    beta_expr = _weighted_ols(X_e, iqr_st[m_e], w[m_e])
    res_expr = iqr_st - (beta_expr[0] + beta_expr[1] * log_f0)

    raw_orth = [log_f0, res_bright, res_breath, res_expr]
    attrs = {}
    for name, arr in zip(CONCEPT_NAMES, raw_orth):
        v = np.isfinite(arr)
        wv = w[v] / np.sum(w[v])
        mu = float(np.sum(wv * arr[v]))
        sd = float(np.sqrt(np.sum(wv * (arr[v] - mu) ** 2)))
        attrs[name] = {"mean": mu, "std": max(sd, 1e-6)}

    return {
        "beta_bright": [float(x) for x in beta_bright],
        "beta_breath": [float(x) for x in beta_breath],
        "beta_expr": [float(x) for x in beta_expr],
        "attributes": attrs,
    }


def transform_orthogonal_concepts(
    raw_rows: list[dict[str, float]],
    fit: dict,
    *,
    clip_z: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform raw voiced acoustics into `(z_targets, valid_mask, raw_orthogonal_values)`."""
    log_f0 = np.array([r["log_f0"] for r in raw_rows], dtype=np.float64)
    v_cent = np.array([r["voiced_centroid_hz"] for r in raw_rows], dtype=np.float64)
    v_flat = np.array([r["voiced_log_flatness"] for r in raw_rows], dtype=np.float64)
    iqr_st = np.array([r["f0_iqr_st"] for r in raw_rows], dtype=np.float64)

    bb = fit["beta_bright"]
    br = fit["beta_breath"]
    be = fit["beta_expr"]

    res_bright = v_cent - (bb[0] + bb[1] * log_f0 + bb[2] * (log_f0**2))
    res_breath = v_flat - (br[0] + br[1] * log_f0 + br[2] * (log_f0**2) + br[3] * res_bright)
    res_expr = iqr_st - (be[0] + be[1] * log_f0)

    cols = [log_f0, res_bright, res_breath, res_expr]
    z_cols, valid_cols = [], []
    for name, arr in zip(CONCEPT_NAMES, cols):
        v = np.isfinite(arr)
        mu = fit["attributes"][name]["mean"]
        sd = fit["attributes"][name]["std"]
        z = np.where(v, (arr - mu) / max(sd, 1e-6), 0.0)
        z = np.clip(z, -clip_z, clip_z)
        z_cols.append(z)
        valid_cols.append(v)
    return (
        np.stack(z_cols, axis=1).astype(np.float32),
        np.stack(valid_cols, axis=1),
        np.stack(cols, axis=1).astype(np.float64),
    )


def apply_bipolar_delta(z_base: torch.Tensor, pos_idx: int, neg_idx: int, delta: float) -> torch.Tensor:
    """Apply signed slider delta to bipolar pair `(pos_idx, neg_idx)` via `s = z[pos] - z[neg]`."""
    z_mod = z_base.clone()
    s_new = float(z_base[pos_idx].item() - z_base[neg_idx].item()) + float(delta)
    z_mod[pos_idx] = max(s_new, 0.0)
    z_mod[neg_idx] = max(-s_new, 0.0)
    return z_mod


def evaluate_bipolar_axis(
    *,
    teacher,
    tokenizer,
    codec,
    decode_fn: Callable[[torch.Tensor], torch.Tensor],
    anchor_names: list[str],
    anchor_z: torch.Tensor,
    pos_idx: int,
    neg_idx: int,
    unit_step: float,
    target_axis_idx: int,
    concept_fit: dict,
    out_dir: Path,
    axis_name: str,
    texts: tuple[str, ...] = DEFAULT_STEERING_TEXTS,
    seeds: tuple[int, ...] = DEFAULT_STEERING_SEEDS,
    alphas: tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0),
) -> dict:
    """Evaluate a signed bipolar pair slider symmetrically across `alphas = (-2, -1, 0, +1, +2)`."""
    cases = []
    rhos, rhos_raw, span_deltas, d_pos1, d_neg1 = [], [], [], [], []
    leak_f0_1x, leak_bright_1x, leak_breath_1x, leak_expr_1x = [], [], [], []
    raw_key_map = {
        0: "pitch",
        1: "raw_voiced_centroid_hz",
        2: "raw_voiced_log_flatness",
        3: "raw_f0_iqr_st",
    }

    for a_i, char in enumerate(anchor_names):
        slug = char.split(":")[-1]
        z_base = anchor_z[a_i]
        renders = []
        vals: dict[float, dict[str, list[float]]] = {
            a: {
                "f0_hz": [],
                "pitch": [],
                "voiced_brightness": [],
                "voiced_breathiness": [],
                "pitch_expressiveness": [],
                "raw_voiced_centroid_hz": [],
                "raw_voiced_log_flatness": [],
                "raw_f0_iqr_st": [],
                "voiced_ratio": [],
            }
            for a in alphas
        }

        for t_idx, text in enumerate(texts):
            for seed in seeds:
                base_wav, sr, fixed_frames = synthesize_from_tokens(
                    teacher, tokenizer, codec, decode_fn(z_base), text, seed=seed, steps=32, cfg_scale=3.0
                )
                for alpha in alphas:
                    if alpha == 0.0:
                        wav = base_wav
                    else:
                        z_mod = apply_bipolar_delta(z_base, pos_idx, neg_idx, alpha * unit_step)
                        wav, sr, _ = synthesize_from_tokens(
                            teacher,
                            tokenizer,
                            codec,
                            decode_fn(z_mod),
                            text,
                            seed=seed,
                            steps=32,
                            cfg_scale=3.0,
                            fixed_frames=fixed_frames,
                        )
                    wav_path = out_dir / slug / f"{axis_name}_t{t_idx}_s{seed}_a{alpha:+.1f}.wav"
                    save_wav(wav_path, wav, sr)
                    va = extract_voiced_acoustics(wav, sr)
                    hl = speech_health(wav, sr)
                    _, _, orth_raw = transform_orthogonal_concepts([va], concept_fit)
                    orth = orth_raw[0]  # [log_f0, res_bright, res_breath, res_expr]

                    if math.isfinite(va["f0_hz"]):
                        vals[alpha]["f0_hz"].append(va["f0_hz"])
                    if math.isfinite(va["voiced_centroid_hz"]):
                        vals[alpha]["raw_voiced_centroid_hz"].append(float(va["voiced_centroid_hz"]))
                    if math.isfinite(va["voiced_log_flatness"]):
                        vals[alpha]["raw_voiced_log_flatness"].append(float(va["voiced_log_flatness"]))
                    if math.isfinite(va["f0_iqr_st"]):
                        vals[alpha]["raw_f0_iqr_st"].append(float(va["f0_iqr_st"]))
                    for k_i, cname in enumerate(CONCEPT_NAMES):
                        if math.isfinite(orth[k_i]):
                            vals[alpha][cname].append(float(orth[k_i]))
                    vals[alpha]["voiced_ratio"].append(hl["voiced_ratio"])

                    renders.append(
                        {
                            "text_idx": t_idx,
                            "seed": seed,
                            "alpha": alpha,
                            "wav": str(wav_path),
                            "f0_hz": round(va["f0_hz"], 2) if math.isfinite(va["f0_hz"]) else None,
                            "voiced_brightness": round(float(orth[1]), 1) if math.isfinite(orth[1]) else None,
                            "voiced_breathiness": round(float(orth[2]), 4) if math.isfinite(orth[2]) else None,
                            "pitch_expressiveness": round(float(orth[3]), 2) if math.isfinite(orth[3]) else None,
                            "health": hl,
                        }
                    )

        curve = {}
        curve_exact: dict[str, dict[str, float | None]] = {}
        for alpha in alphas:
            vb = vals[alpha]
            key = f"{alpha:+.1f}"
            exact = {
                "f0_hz": float(np.mean(vb["f0_hz"])) if vb["f0_hz"] else None,
                "pitch": float(np.mean(vb["pitch"])) if vb["pitch"] else None,
                "voiced_brightness": float(np.mean(vb["voiced_brightness"])) if vb["voiced_brightness"] else None,
                "voiced_breathiness": float(np.mean(vb["voiced_breathiness"])) if vb["voiced_breathiness"] else None,
                "pitch_expressiveness": float(np.mean(vb["pitch_expressiveness"])) if vb["pitch_expressiveness"] else None,
                "raw_voiced_centroid_hz": float(np.mean(vb["raw_voiced_centroid_hz"])) if vb["raw_voiced_centroid_hz"] else None,
                "raw_voiced_log_flatness": float(np.mean(vb["raw_voiced_log_flatness"])) if vb["raw_voiced_log_flatness"] else None,
                "raw_f0_iqr_st": float(np.mean(vb["raw_f0_iqr_st"])) if vb["raw_f0_iqr_st"] else None,
                "voiced_ratio": float(np.mean(vb["voiced_ratio"])),
            }
            curve_exact[key] = exact
            curve[key] = {
                "f0_hz": round(exact["f0_hz"], 2) if exact["f0_hz"] is not None else None,
                "pitch": round(exact["pitch"], 4) if exact["pitch"] is not None else None,
                "voiced_brightness": round(exact["voiced_brightness"], 1) if exact["voiced_brightness"] is not None else None,
                "voiced_breathiness": round(exact["voiced_breathiness"], 4) if exact["voiced_breathiness"] is not None else None,
                "pitch_expressiveness": round(exact["pitch_expressiveness"], 2) if exact["pitch_expressiveness"] is not None else None,
                "raw_voiced_centroid_hz": round(exact["raw_voiced_centroid_hz"], 1) if exact["raw_voiced_centroid_hz"] is not None else None,
                "raw_voiced_log_flatness": round(exact["raw_voiced_log_flatness"], 4) if exact["raw_voiced_log_flatness"] is not None else None,
                "raw_f0_iqr_st": round(exact["raw_f0_iqr_st"], 2) if exact["raw_f0_iqr_st"] is not None else None,
                "voiced_ratio": round(exact["voiced_ratio"], 3),
            }

        t_name = CONCEPT_NAMES[target_axis_idx]
        raw_t_name = raw_key_map[target_axis_idx]
        series = [curve_exact[f"{a:+.1f}"][t_name] for a in alphas]
        raw_series = [curve_exact[f"{a:+.1f}"][raw_t_name] for a in alphas]
        if all(v is not None and math.isfinite(v) for v in raw_series):
            rho_raw, _ = spearmanr(alphas, raw_series)
            rho_raw = float(rho_raw) if np.isfinite(rho_raw) else 0.0
            rhos_raw.append(rho_raw)
        else:
            rho_raw = None
        if all(v is not None and math.isfinite(v) for v in series):
            rho, _ = spearmanr(alphas, series)
            rho = float(rho) if np.isfinite(rho) else 0.0
            rhos.append(rho)
            scale = 12.0 if target_axis_idx == 0 else 1.0  # convert log2(f0) to semitones
            span = (curve_exact["+2.0"][t_name] - curve_exact["-2.0"][t_name]) * scale
            dp1 = (curve_exact["+1.0"][t_name] - curve_exact["+0.0"][t_name]) * scale
            dn1 = (curve_exact["-1.0"][t_name] - curve_exact["+0.0"][t_name]) * scale
            span_deltas.append(span)
            d_pos1.append(dp1)
            d_neg1.append(dn1)
        else:
            rho, span, dp1, dn1 = None, None, None, None

        # Average absolute shift at |alpha|=1.0 across all 4 axes for cross-axis leakage reporting
        def avg_abs_shift(metric: str, mult: float = 1.0) -> float | None:
            v0, vp, vn = curve_exact["+0.0"][metric], curve_exact["+1.0"][metric], curve_exact["-1.0"][metric]
            if v0 is None or vp is None or vn is None:
                return None
            return 0.5 * (abs(vp - v0) + abs(vn - v0)) * mult

        lf0 = avg_abs_shift("pitch", 12.0)
        lbr = avg_abs_shift("voiced_brightness", 1.0)
        lbt = avg_abs_shift("voiced_breathiness", 1.0)
        lex = avg_abs_shift("pitch_expressiveness", 1.0)
        if lf0 is not None:
            leak_f0_1x.append(lf0)
        if lbr is not None:
            leak_bright_1x.append(lbr)
        if lbt is not None:
            leak_breath_1x.append(lbt)
        if lex is not None:
            leak_expr_1x.append(lex)

        cases.append(
            {
                "character": char,
                "base_signed_s": round(float(z_base[pos_idx].item() - z_base[neg_idx].item()), 4),
                "spearman_full": round(rho, 4) if rho is not None else None,
                "spearman_raw": round(rho_raw, 4) if rho_raw is not None else None,
                "span_neg2_to_pos2": round(span, 3) if span is not None else None,
                "delta_0_to_pos1": round(dp1, 3) if dp1 is not None else None,
                "delta_0_to_neg1": round(dn1, 3) if dn1 is not None else None,
                "abs_shift_1x": {
                    "pitch_st": round(lf0, 2) if lf0 is not None else None,
                    "brightness_hz": round(lbr, 1) if lbr is not None else None,
                    "breathiness_log10": round(lbt, 4) if lbt is not None else None,
                    "expressiveness_st": round(lex, 2) if lex is not None else None,
                },
                "curve": curve,
                "renders": renders,
            }
        )

    unit_map = {0: "semitones", 1: "Hz", 2: "log10_flat", 3: "semitones"}
    return {
        "pos_feature": pos_idx,
        "neg_feature": neg_idx,
        "unit_step": round(float(unit_step), 4),
        "target_concept": CONCEPT_NAMES[target_axis_idx],
        "unit": unit_map[target_axis_idx],
        "mean_spearman_full": round(float(np.mean(rhos)), 4) if rhos else None,
        "mean_spearman_raw": round(float(np.mean(rhos_raw)), 4) if rhos_raw else None,
        "mean_span_neg2_to_pos2": round(float(np.mean(span_deltas)), 3) if span_deltas else None,
        "mean_delta_0_to_pos1": round(float(np.mean(d_pos1)), 3) if d_pos1 else None,
        "mean_delta_0_to_neg1": round(float(np.mean(d_neg1)), 3) if d_neg1 else None,
        "mean_abs_shift_1x": {
            "pitch_st": round(float(np.mean(leak_f0_1x)), 2) if leak_f0_1x else None,
            "brightness_hz": round(float(np.mean(leak_bright_1x)), 1) if leak_bright_1x else None,
            "breathiness_log10": round(float(np.mean(leak_breath_1x)), 4) if leak_breath_1x else None,
            "expressiveness_st": round(float(np.mean(leak_expr_1x)), 2) if leak_expr_1x else None,
        },
        "cases": cases,
    }


def evaluate_compositional_2d(
    *,
    teacher,
    tokenizer,
    codec,
    decode_fn: Callable[[torch.Tensor], torch.Tensor],
    anchor_name: str,
    z_base: torch.Tensor,
    axis_a: tuple[str, int, int, float, int],  # (name, pos, neg, unit, target_idx)
    axis_b: tuple[str, int, int, float, int],
    concept_fit: dict,
    out_dir: Path,
    grid: tuple[float, ...] = (-1.5, 0.0, 1.5),
    text: str = DEFAULT_STEERING_TEXTS[0],
    seed: int = 42,
) -> dict:
    """Evaluate 3x3 simultaneous 2D bipolar steering (e.g. Pitch x Brightness) for additivity & health."""
    name_a, pos_a, neg_a, step_a, idx_a = axis_a
    name_b, pos_b, neg_b, step_b, idx_b = axis_b
    slug = anchor_name.split(":")[-1]
    base_wav, sr, fixed_frames = synthesize_from_tokens(
        teacher, tokenizer, codec, decode_fn(z_base), text, seed=seed, steps=32, cfg_scale=3.0
    )

    cells = []
    for aa in grid:
        for ab in grid:
            if aa == 0.0 and ab == 0.0:
                wav = base_wav
            else:
                z_mod = apply_bipolar_delta(z_base, pos_a, neg_a, aa * step_a)
                z_mod = apply_bipolar_delta(z_mod, pos_b, neg_b, ab * step_b)
                wav, sr, _ = synthesize_from_tokens(
                    teacher,
                    tokenizer,
                    codec,
                    decode_fn(z_mod),
                    text,
                    seed=seed,
                    steps=32,
                    cfg_scale=3.0,
                    fixed_frames=fixed_frames,
                )
            p = out_dir / slug / f"{name_a}{aa:+.1f}_{name_b}{ab:+.1f}.wav"
            save_wav(p, wav, sr)
            va = extract_voiced_acoustics(wav, sr)
            hl = speech_health(wav, sr)
            _, _, orth_raw = transform_orthogonal_concepts([va], concept_fit)
            orth = orth_raw[0]
            cells.append(
                {
                    "alpha_a": aa,
                    "alpha_b": ab,
                    "wav": str(p),
                    "f0_hz": round(va["f0_hz"], 2) if math.isfinite(va["f0_hz"]) else None,
                    "val_a": round(float(orth[idx_a]), 4) if math.isfinite(orth[idx_a]) else None,
                    "val_b": round(float(orth[idx_b]), 4) if math.isfinite(orth[idx_b]) else None,
                    "health": hl,
                }
            )
    return {
        "anchor": anchor_name,
        "axis_a": name_a,
        "axis_b": name_b,
        "grid": list(grid),
        "cells": cells,
    }
