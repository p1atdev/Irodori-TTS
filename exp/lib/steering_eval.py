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
