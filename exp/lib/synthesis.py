"""Speech synthesis from speaker conditioning tokens and objective acoustic metrics."""

from __future__ import annotations

import math
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from irodori_tts.codec import DACVAECodec, unpatchify_latent
from irodori_tts.palette_runtime import duration_log_frames, encode_reference, encode_text
from irodori_tts.rf import sample_euler_rf_cfg


@torch.inference_mode()
def synthesize_from_tokens(
    model,
    tokenizer,
    codec: DACVAECodec,
    speaker_tokens: torch.Tensor,
    text: str,
    *,
    seed: int = 42,
    steps: int = 32,
    cfg_scale: float = 3.0,
    max_seconds: float = 12.0,
    fixed_frames: int | None = None,
) -> tuple[np.ndarray, int, int]:
    """Synthesize waveform from `(T, 768)` or `(1, T, 768)` speaker tokens."""
    device = model.device
    if speaker_tokens.ndim == 2:
        speaker_tokens = speaker_tokens.unsqueeze(0)
    speaker = speaker_tokens.to(device=device, dtype=model.dtype)
    speaker_mask = torch.ones(speaker.shape[:2], dtype=torch.bool, device=device)

    ids, text_mask, text_state, duration_features = encode_text(model, tokenizer, text)
    if fixed_frames is None:
        log_dur = duration_log_frames(
            model, text_state, text_mask, speaker, speaker_mask, duration_features
        )
        rate = codec.sample_rate / codec.model.hop_length
        frames = max(
            math.ceil(2.0 * rate),
            min(math.floor(max_seconds * rate), round(torch.expm1(log_dur).item())),
        )
    else:
        frames = int(fixed_frames)

    empty = torch.zeros(1, 1, device=device, dtype=torch.long)
    z = sample_euler_rf_cfg(
        model,
        ids,
        text_mask,
        None,
        None,
        math.ceil(frames / model.cfg.latent_patch_size),
        caption_input_ids=empty,
        caption_mask=empty.bool(),
        speaker_state_override=speaker,
        speaker_mask_override=speaker_mask,
        num_steps=steps,
        cfg_scale=cfg_scale,
        cfg_guidance_mode="joint",
        seed=seed,
    )
    audio = codec.decode_latent(
        unpatchify_latent(z, model.cfg.latent_patch_size, model.cfg.latent_dim).float()
    )
    if not torch.isfinite(audio).all():
        raise ValueError("Generated waveform contains non-finite values")
    wav = audio[0, 0].float().cpu().numpy()
    return wav, codec.sample_rate, frames


@torch.inference_mode()
def refiner_speaker_vector(model, codec: DACVAECodec, wav: np.ndarray, sr: int) -> torch.Tensor:
    """Extract normalized Irodori refiner summary vector `(768,)` from a waveform."""
    tensor = torch.from_numpy(wav.astype(np.float32))[None, :]
    latent = codec.encode_waveform(tensor, sr)
    state = encode_reference(model, latent)
    return F.normalize(state[0, 0].float(), dim=0).cpu()


def acoustic_summary(wav: np.ndarray, sr: int) -> dict[str, float]:
    """Compute basic objective acoustic descriptors (F0, spectral centroid, MFCC mean)."""
    wav = wav.astype(np.float32)
    f0 = librosa.yin(wav, fmin=60.0, fmax=600.0, sr=sr)
    voiced = f0[np.isfinite(f0) & (f0 > 65.0) & (f0 < 580.0)]
    f0_med = float(np.median(voiced)) if len(voiced) >= 5 else float("nan")
    f0_iqr = float(np.percentile(voiced, 75) - np.percentile(voiced, 25)) if len(voiced) >= 5 else float("nan")
    centroid = float(np.median(librosa.feature.spectral_centroid(y=wav, sr=sr)))
    rms = float(np.sqrt(np.mean(wav**2)))
    return {
        "duration_s": round(len(wav) / sr, 3),
        "f0_median_hz": round(f0_med, 2) if math.isfinite(f0_med) else None,
        "f0_iqr_hz": round(f0_iqr, 2) if math.isfinite(f0_iqr) else None,
        "spectral_centroid_hz": round(centroid, 1),
        "rms": round(rms, 4),
    }


def mfcc_cosine(wav_a: np.ndarray, sr_a: int, wav_b: np.ndarray, sr_b: int) -> float:
    """Cosine similarity of mean-pooled MFCCs (excluding C0 energy)."""
    target_sr = 24000
    a = librosa.resample(wav_a, orig_sr=sr_a, target_sr=target_sr) if sr_a != target_sr else wav_a
    b = librosa.resample(wav_b, orig_sr=sr_b, target_sr=target_sr) if sr_b != target_sr else wav_b
    ma = librosa.feature.mfcc(y=a.astype(np.float32), sr=target_sr, n_mfcc=20)[1:].mean(axis=1)
    mb = librosa.feature.mfcc(y=b.astype(np.float32), sr=target_sr, n_mfcc=20)[1:].mean(axis=1)
    denom = float(np.linalg.norm(ma) * np.linalg.norm(mb))
    return float(np.dot(ma, mb) / max(denom, 1e-8))


def save_wav(path: Path, wav: np.ndarray, sr: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wav, sr, subtype="PCM_16")
