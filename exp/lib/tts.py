"""Offline loader and speaker-conditioned synthesis helpers for Irodori-TTS-v4.1-Small."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from irodori_tts.codec import DACVAECodec, patchify_latent, unpatchify_latent
from irodori_tts.config import ModelConfig, merge_dataclass_overrides
from irodori_tts.duration import build_duration_features
from irodori_tts.inference_runtime import (
    _load_audio,
    _load_checkpoint_for_inference,
    _move_inference_module,
    _resolve_tokenizer_source,
    find_flattening_point,
    resolve_cfg_scales,
    resolve_runtime_dtype,
)
from irodori_tts.model import TextToLatentRFDiT, patch_sequence_with_mask
from irodori_tts.rf import sample_euler_rf_cfg
from irodori_tts.text_normalization import normalize_text
from irodori_tts.token_split import SPLIT_TOKENIZER_REPO
from irodori_tts.tokenizer import PretrainedTextTokenizer

from .paths import BASE_MODEL_PATH, CODEC_PATH


@dataclass
class LoadedTTSRuntime:
    model: TextToLatentRFDiT
    model_cfg: ModelConfig
    train_cfg: dict | None
    tokenizer: PretrainedTextTokenizer
    caption_tokenizer: PretrainedTextTokenizer | None
    codec: DACVAECodec
    device: torch.device


def load_tts_runtime(
    checkpoint_path: Path | str = BASE_MODEL_PATH,
    codec_path: Path | str = CODEC_PATH,
    *,
    device: str = "cuda",
    model_precision: str = "bf16",
    codec_precision: str = "fp32",
    split_rare_tokens: bool = True,
) -> LoadedTTSRuntime:
    """Load frozen Irodori-TTS-v4.1-Small, tokenizers, and DACVAE codec purely from local files."""
    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Base checkpoint not found: {ckpt}")
    codec_file = Path(codec_path)
    if not codec_file.exists():
        raise FileNotFoundError(f"DACVAE checkpoint not found: {codec_file}")

    runtime_device = torch.device(device)
    model_dtype = resolve_runtime_dtype(precision=model_precision, device=runtime_device)
    codec_dtype = resolve_runtime_dtype(precision=codec_precision, device=runtime_device)

    model_state, model_cfg_dict, train_cfg, text_encoder_config = _load_checkpoint_for_inference(ckpt)
    model_cfg = merge_dataclass_overrides(
        ModelConfig(),
        model_cfg_dict,
        section="checkpoint model_config",
    )

    model = TextToLatentRFDiT(
        model_cfg,
        pretrained_backbone_config=text_encoder_config,
        load_pretrained_backbone_weights=not model_cfg.use_pretrained_text_encoder,
    )
    model.load_state_dict(
        model_state,
        assign=bool(model_cfg.use_pretrained_text_encoder),
    )
    model = _move_inference_module(model, device=runtime_device, dtype=model_dtype)
    model.gradient_checkpointing = False
    model.requires_grad_(False).eval()

    text_tokenizer_source, text_tokenizer_is_local = _resolve_tokenizer_source(
        ckpt, model_cfg.text_tokenizer_repo
    )
    tokenizer = PretrainedTextTokenizer.from_pretrained(
        repo_id=text_tokenizer_source,
        add_bos=bool(model_cfg.text_add_bos),
        local_files_only=text_tokenizer_is_local,
        revision=None if text_tokenizer_is_local else model_cfg.text_encoder_revision,
    )
    if split_rare_tokens and model_cfg.text_tokenizer_repo == SPLIT_TOKENIZER_REPO:
        tokenizer.enable_rare_token_split()

    caption_tokenizer = None
    if model_cfg.use_caption_condition:
        cap_src, cap_local = _resolve_tokenizer_source(ckpt, model_cfg.caption_tokenizer_repo_resolved)
        if cap_src == text_tokenizer_source and model_cfg.caption_add_bos_resolved == model_cfg.text_add_bos:
            caption_tokenizer = tokenizer
        else:
            caption_tokenizer = PretrainedTextTokenizer.from_pretrained(
                repo_id=cap_src,
                add_bos=model_cfg.caption_add_bos_resolved,
                local_files_only=cap_local,
                revision=None if cap_local else model_cfg.text_encoder_revision,
            )

    codec = DACVAECodec.load(
        repo_id=str(codec_file),
        device=str(runtime_device),
        dtype=codec_dtype,
        deterministic_encode=True,
        deterministic_decode=True,
    )
    codec.model.requires_grad_(False).eval()

    return LoadedTTSRuntime(
        model=model,
        model_cfg=model_cfg,
        train_cfg=train_cfg if isinstance(train_cfg, dict) else None,
        tokenizer=tokenizer,
        caption_tokenizer=caption_tokenizer,
        codec=codec,
        device=runtime_device,
    )


@torch.inference_mode()
def encode_reference_latents(
    model: TextToLatentRFDiT,
    ref_latent: torch.Tensor,
    ref_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ReferenceLatentEncoder + speaker_norm + _prepend_masked_mean_token."""
    if ref_latent.ndim == 2:
        ref_latent = ref_latent.unsqueeze(0)
    if ref_latent.ndim != 3:
        raise ValueError(f"Expected ref_latent (B, T, D) or (T, D), got {tuple(ref_latent.shape)}")

    device = model.device
    dtype = model.dtype
    ref_latent = patchify_latent(ref_latent, model.cfg.latent_patch_size).to(device=device, dtype=dtype)
    if ref_mask is None:
        ref_mask = torch.ones(ref_latent.shape[:2], dtype=torch.bool, device=device)
    else:
        if ref_mask.ndim == 1:
            ref_mask = ref_mask.unsqueeze(0)
        ref_mask = ref_mask[:, : ref_latent.shape[1]].to(device=device, dtype=torch.bool)

    ref_latent_p, ref_mask_p = patch_sequence_with_mask(
        seq=ref_latent,
        mask=ref_mask,
        patch_size=model.cfg.speaker_patch_size,
    )
    if ref_latent_p.shape[1] == 0:
        raise ValueError("Reference latent became empty after speaker_patch_size patching.")
    ref_state = model.speaker_encoder(ref_latent_p, ref_mask_p)
    ref_state = model.speaker_norm(ref_state)
    ref_state, ref_mask_out = model._prepend_masked_mean_token(ref_state, ref_mask_p)
    return ref_state, ref_mask_out


@torch.inference_mode()
def extract_refiner_mean_vector(
    model: TextToLatentRFDiT,
    codec: DACVAECodec,
    audio_path: Path | str,
    *,
    normalize_db: float | None = -16.0,
    ensure_max: bool = True,
) -> torch.Tensor:
    """Encode a waveform file with DACVAE and return L2-normalized 768-d masked mean token."""
    wav, sr = _load_audio(audio_path)
    latent = codec.encode_waveform(
        wav.unsqueeze(0),
        sample_rate=int(sr),
        normalize_db=normalize_db,
        ensure_max=ensure_max,
    )
    if latent.shape[1] < model.cfg.speaker_patch_size:
        pad_len = model.cfg.speaker_patch_size - latent.shape[1]
        latent = F.pad(latent, (0, 0, 0, pad_len))
    ref_state, _ = encode_reference_latents(model, latent)
    mean_vec = ref_state[0, 0].float().cpu()
    return F.normalize(mean_vec, dim=0)


@torch.inference_mode()
def synthesize_with_info(
    model: TextToLatentRFDiT,
    tokenizer: PretrainedTextTokenizer,
    codec: DACVAECodec,
    speaker_tokens: torch.Tensor | None,
    text: str,
    *,
    caption: str = "",
    caption_tokenizer: PretrainedTextTokenizer | None = None,
    seed: int = 42,
    num_steps: int = 32,
    cfg_scale_text: float = 3.0,
    cfg_scale_speaker: float = 5.0,
    cfg_scale_caption: float = 0.0,
    cfg_guidance_mode: str = "independent",
    max_seconds: float = 12.0,
    min_seconds: float = 0.5,
    duration_scale: float = 1.0,
    speaker_mask: torch.Tensor | None = None,
    ref_latent: torch.Tensor | None = None,
    ref_mask: torch.Tensor | None = None,
    no_ref: bool = False,
    cfg_min_t: float = 0.5,
    cfg_max_t: float = 1.0,
    speaker_kv_scale: float | None = None,
    speaker_kv_min_t: float = 0.9,
    speaker_kv_max_layers: int | None = None,
    t_schedule_mode: str = "linear",
    sway_coeff: float = -1.0,
    speaker_uncond_mode: str = "mask",
    trim_tail: bool = True,
    tail_window_size: int = 20,
    tail_std_threshold: float = 0.05,
    tail_mean_threshold: float = 0.1,
    max_text_len: int = 256,
    max_caption_len: int = 512,
) -> tuple[torch.Tensor, dict]:
    """Synthesize 48kHz mono audio using speaker_tokens override, raw ref_latent, or no_ref."""
    device = model.device
    dtype = model.dtype

    normalized_text = normalize_text(str(text)).strip()
    if not normalized_text:
        raise ValueError("text became empty after normalization.")

    text_ids, text_mask = tokenizer.batch_encode([normalized_text], max_length=max_text_len)
    text_ids = text_ids.to(device)
    text_mask = text_mask.to(device)

    caption_ids = None
    caption_mask = None
    has_caption_text = False
    if model.cfg.use_caption_condition:
        cap_tok = caption_tokenizer if caption_tokenizer is not None else tokenizer
        cap_str = "" if caption is None else str(caption).strip()
        has_caption_text = cap_str != ""
        caption_ids, caption_mask = cap_tok.batch_encode([cap_str], max_length=max_caption_len)
        if not has_caption_text:
            caption_mask.zero_()
        caption_ids = caption_ids.to(device)
        caption_mask = caption_mask.to(device)

    speaker_state_override = None
    speaker_mask_override = None
    ref_latent_patched = None
    ref_mask_tensor = None

    if no_ref:
        use_speaker_for_request = False
        ref_len = max(1, int(model.cfg.speaker_patch_size))
        ref_latent_patched = torch.zeros(
            (1, ref_len, model.cfg.latent_dim * model.cfg.latent_patch_size),
            device=device,
            dtype=dtype,
        )
        ref_mask_tensor = torch.zeros((1, ref_len), dtype=torch.bool, device=device)
    elif speaker_tokens is not None:
        use_speaker_for_request = True
        st = speaker_tokens.to(device=device, dtype=dtype)
        if st.ndim == 2:
            st = st.unsqueeze(0)
        speaker_state_override = st
        if speaker_mask is not None:
            sm = speaker_mask.to(device=device, dtype=torch.bool)
            if sm.ndim == 1:
                sm = sm.unsqueeze(0)
            speaker_mask_override = sm
        else:
            speaker_mask_override = torch.ones(st.shape[:2], dtype=torch.bool, device=device)
    elif ref_latent is not None:
        use_speaker_for_request = True
        rl = ref_latent.to(device=device, dtype=dtype)
        if rl.ndim == 2:
            rl = rl.unsqueeze(0)
        ref_latent_patched = patchify_latent(rl, model.cfg.latent_patch_size)
        if ref_mask is None:
            ref_mask_tensor = torch.ones(
                ref_latent_patched.shape[:2], dtype=torch.bool, device=device
            )
        else:
            rm = ref_mask.to(device=device, dtype=torch.bool)
            if rm.ndim == 1:
                rm = rm.unsqueeze(0)
            ref_mask_tensor = rm[:, : ref_latent_patched.shape[1]]
    else:
        raise ValueError("Provide speaker_tokens, ref_latent, or set no_ref=True.")

    eff_cfg_text, eff_cfg_caption, eff_cfg_speaker, _ = resolve_cfg_scales(
        cfg_guidance_mode=cfg_guidance_mode,
        cfg_scale_text=cfg_scale_text,
        cfg_scale_caption=cfg_scale_caption,
        cfg_scale_speaker=cfg_scale_speaker,
        cfg_scale=None,
        use_caption_condition=has_caption_text,
        use_speaker_condition=use_speaker_for_request,
    )

    hop_length = int(codec.model.hop_length)
    has_speaker_duration = torch.tensor([use_speaker_for_request], dtype=torch.bool, device=device)
    duration_features = build_duration_features(
        [normalized_text],
        token_counts=text_mask.sum(dim=1),
        max_text_len=max_text_len,
        has_speaker=has_speaker_duration,
    ).to(device)
    (
        dur_text_state,
        dur_text_mask,
        dur_speaker_state,
        dur_speaker_mask,
        dur_caption_state,
        dur_caption_mask,
    ) = model.encode_conditions(
        text_input_ids=text_ids,
        text_mask=text_mask,
        ref_latent=ref_latent_patched,
        ref_mask=ref_mask_tensor,
        caption_input_ids=caption_ids,
        caption_mask=caption_mask,
        speaker_state_override=speaker_state_override,
        speaker_mask_override=speaker_mask_override,
        speaker_uncond_mode=speaker_uncond_mode,
    )
    token_sum = (
        getattr(model.duration_predictor, "token_out_proj", None) is not None
        and dur_text_state.shape[1] == text_ids.shape[1]
    )
    pred_out = model.predict_duration_log_frames(
        text_state=dur_text_state,
        text_mask=dur_text_mask,
        speaker_state=dur_speaker_state,
        speaker_mask=dur_speaker_mask,
        caption_state=dur_caption_state,
        caption_mask=dur_caption_mask,
        duration_features=duration_features,
        has_speaker=has_speaker_duration,
        has_caption=torch.tensor([has_caption_text], dtype=torch.bool, device=device)
        if model.cfg.use_caption_condition
        else None,
        return_token_frames=token_sum,
    )
    pred_log_frames = pred_out[0] if token_sum else pred_out
    pred_frames = float(torch.expm1(pred_log_frames).float().mean().item())
    min_frames = max(1, math.ceil(min_seconds * codec.sample_rate / hop_length))
    max_frames = max(1, math.floor(max_seconds * codec.sample_rate / hop_length))
    latent_steps = max(min_frames, min(max_frames, int(round(pred_frames * duration_scale))))
    patched_steps = math.ceil(latent_steps / model.cfg.latent_patch_size)

    z_patched = sample_euler_rf_cfg(
        model=model,
        text_input_ids=text_ids,
        text_mask=text_mask,
        ref_latent=ref_latent_patched,
        ref_mask=ref_mask_tensor,
        sequence_length=patched_steps,
        caption_input_ids=caption_ids,
        caption_mask=caption_mask,
        speaker_state_override=speaker_state_override,
        speaker_mask_override=speaker_mask_override,
        speaker_uncond_mode=speaker_uncond_mode,
        num_steps=int(num_steps),
        cfg_scale_text=eff_cfg_text,
        cfg_scale_caption=eff_cfg_caption,
        cfg_scale_speaker=eff_cfg_speaker,
        cfg_guidance_mode=cfg_guidance_mode,
        cfg_min_t=float(cfg_min_t),
        cfg_max_t=float(cfg_max_t),
        seed=int(seed),
        use_context_kv_cache=True,
        speaker_kv_scale=speaker_kv_scale if use_speaker_for_request else None,
        speaker_kv_max_layers=speaker_kv_max_layers,
        speaker_kv_min_t=speaker_kv_min_t if (use_speaker_for_request and speaker_kv_scale is not None) else None,
        t_schedule_mode=t_schedule_mode,
        sway_coeff=sway_coeff,
    )
    z = unpatchify_latent(
        z_patched,
        patch_size=model.cfg.latent_patch_size,
        latent_dim=model.cfg.latent_dim,
    )[:, :latent_steps]
    audio = codec.decode_latent(z).cpu()[0, 0].to(dtype=torch.float32)
    max_samples = latent_steps * hop_length
    trimmed_samples = max_samples
    if trim_tail:
        flat_pt = find_flattening_point(
            z[0],
            window_size=tail_window_size,
            std_threshold=tail_std_threshold,
            mean_threshold=tail_mean_threshold,
        )
        flat_samples = int(flat_pt * hop_length)
        if flat_samples > 0:
            trimmed_samples = min(max_samples, flat_samples)
    audio = audio[:trimmed_samples].contiguous()
    info = {
        "predicted_frames": pred_frames,
        "latent_steps": latent_steps,
        "predicted_seconds": float(latent_steps * hop_length / codec.sample_rate),
        "trimmed_seconds": float(audio.numel() / codec.sample_rate),
        "sample_rate": int(codec.sample_rate),
    }
    return audio, info


@torch.inference_mode()
def synthesize_from_speaker_tokens(
    model: TextToLatentRFDiT,
    tokenizer: PretrainedTextTokenizer,
    codec: DACVAECodec,
    speaker_tokens: torch.Tensor | None,
    text: str,
    *,
    caption: str = "",
    seed: int = 42,
    num_steps: int = 32,
    cfg_scale_text: float = 3.0,
    cfg_scale_speaker: float = 5.0,
    cfg_scale_caption: float = 0.0,
    cfg_guidance_mode: str = "independent",
    max_seconds: float = 12.0,
    **kwargs,
) -> torch.Tensor:
    """Synthesize 48kHz mono float32 waveform tensor from speaker_tokens (or ref_latent/no_ref)."""
    audio, _ = synthesize_with_info(
        model,
        tokenizer,
        codec,
        speaker_tokens,
        text,
        caption=caption,
        seed=seed,
        num_steps=num_steps,
        cfg_scale_text=cfg_scale_text,
        cfg_scale_speaker=cfg_scale_speaker,
        cfg_scale_caption=cfg_scale_caption,
        cfg_guidance_mode=cfg_guidance_mode,
        max_seconds=max_seconds,
        **kwargs,
    )
    return audio
