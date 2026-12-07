"""Shared model loading and conditioning for Palette cache/training/inference."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .palette_io import atomic_json, file_sha256, require_space


def ensure_models(root: Path) -> dict:
    from huggingface_hub import HfApi, snapshot_download

    location = root / "models.json"
    repos = {
        "base": "Aratako/Irodori-TTS-v4.1-Small",
        "codec": "Aratako/Semantic-DACVAE-Japanese-32dim",
    }
    assets = json.loads(location.read_text()) if location.exists() else {}
    for key, repo in repos.items():
        if key not in assets:
            info = HfApi().model_info(repo, files_metadata=True)
            filename = "model.safetensors" if key == "base" else "weights.pth"
            expected = sum(f.size or 0 for f in info.siblings if f.rfilename == filename)
            require_space(root, expected)
            assets[key] = {"repo": repo, "revision": info.sha, "filename": filename}
            atomic_json(location, assets)
        entry = assets[key]
        directory = Path(
            snapshot_download(
                repo_id=repo,
                revision=entry["revision"],
                allow_patterns=[entry["filename"], "tokenizer/*"],
            )
        )
        path = directory / entry["filename"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if "sha256" not in entry:
            entry["sha256"] = file_sha256(path)
        entry["path"] = str(path)
        atomic_json(location, assets)
    return assets


def load_base(path: str | Path, device: str = "cuda", precision: str = "bf16"):
    from .config import ModelConfig, merge_dataclass_overrides
    from .inference_runtime import (
        _load_checkpoint_for_inference,
        _move_inference_module,
        _resolve_tokenizer_source,
    )
    from .model import TextToLatentRFDiT
    from .tokenizer import PretrainedTextTokenizer

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable in this process. Run on the GPU host, or use --device cpu --precision fp32."
        )
    weights, raw_cfg, _, text_config = _load_checkpoint_for_inference(Path(path))
    cfg = merge_dataclass_overrides(ModelConfig(), raw_cfg, section="palette base checkpoint")
    if cfg.flow_parameterization != "rf_velocity" or not cfg.use_speaker_condition_resolved:
        raise ValueError("Palette requires an RF velocity checkpoint with reference conditioning")
    model = TextToLatentRFDiT(
        cfg, pretrained_backbone_config=text_config, load_pretrained_backbone_weights=False
    )
    model.load_state_dict(weights, assign=True)
    del weights
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    model = _move_inference_module(model, device=torch.device(device), dtype=dtype)
    model.requires_grad_(False).eval()
    source, local = _resolve_tokenizer_source(Path(path), cfg.text_tokenizer_repo)
    tokenizer = PretrainedTextTokenizer.from_pretrained(
        source,
        add_bos=cfg.text_add_bos,
        local_files_only=local,
        revision=None if local else cfg.text_encoder_revision,
    )
    return model, tokenizer


def encode_reference(model, latent: torch.Tensor) -> torch.Tensor:
    from .codec import patchify_latent
    from .model import patch_sequence_with_mask

    latent = patchify_latent(latent, model.cfg.latent_patch_size).to(
        device=model.device, dtype=model.dtype
    )
    mask = torch.ones(latent.shape[:2], dtype=torch.bool, device=latent.device)
    latent, mask = patch_sequence_with_mask(latent, mask, model.cfg.speaker_patch_size)
    state = model.speaker_norm(model.speaker_encoder(latent, mask))
    state, mask = model._prepend_masked_mean_token(state, mask)
    return state[:, mask[0]]


def encode_text(model, tokenizer, text: str):
    from .duration import build_duration_features

    ids, mask = tokenizer.batch_encode([text])
    if ids.shape[1] > 256:
        raise ValueError(
            "Target text exceeds 256 tokens; shorten it rather than silently truncating"
        )
    ids, mask = ids.to(model.device), mask.to(model.device)
    if model.pretrained_text_backbone is None:
        state = model.text_encoder(ids, mask)
    else:
        state = model.text_encoder(model.pretrained_text_backbone, ids, mask)
    state = model.text_norm(state)
    features = build_duration_features(
        [text], token_counts=mask.sum(dim=1), max_text_len=256, has_speaker=[True]
    ).to(model.device)
    return ids, mask, state, features


def duration_log_frames(model, text_state, text_mask, speaker, speaker_mask, features):
    batch = text_state.shape[0]
    caption = torch.zeros(
        batch, 1, model.cfg.caption_dim_resolved, device=text_state.device, dtype=text_state.dtype
    )
    caption_mask = torch.zeros(batch, 1, device=text_state.device, dtype=torch.bool)
    return model.predict_duration_log_frames(
        text_state=text_state,
        text_mask=text_mask,
        speaker_state=speaker,
        speaker_mask=speaker_mask,
        caption_state=caption,
        caption_mask=caption_mask,
        duration_features=features,
        has_speaker=torch.ones(batch, device=text_state.device, dtype=torch.bool),
        has_caption=torch.zeros(batch, device=text_state.device, dtype=torch.bool),
        detach_condition=False,
    )


def velocity(model, x, t, text_state, text_mask, speaker, speaker_mask, latent_mask):
    caption = torch.zeros(
        x.shape[0], 1, model.cfg.caption_dim_resolved, device=x.device, dtype=x.dtype
    )
    return model.forward_with_encoded_conditions(
        x_t=x,
        t=t,
        text_state=text_state,
        text_mask=text_mask,
        speaker_state=speaker,
        speaker_mask=speaker_mask,
        caption_state=caption,
        caption_mask=torch.zeros(x.shape[0], 1, device=x.device, dtype=torch.bool),
        latent_mask=latent_mask,
    )


def load_duration_model(path, device="cuda", precision="bf16"):
    """Only the small duration head is placed on GPU during SAE training."""
    from .config import ModelConfig, merge_dataclass_overrides
    from .inference_runtime import _load_checkpoint_for_inference
    from .model import DurationPredictor, TextToLatentRFDiT

    weights, raw_cfg, _, _ = _load_checkpoint_for_inference(Path(path))
    cfg = merge_dataclass_overrides(ModelConfig(), raw_cfg, section="palette duration")

    class DurationOnly(torch.nn.Module):
        predict_duration_log_frames = TextToLatentRFDiT.predict_duration_log_frames

    model = DurationOnly()
    model.cfg = cfg
    model.duration_predictor = DurationPredictor(
        text_dim=cfg.text_dim,
        aux_dim=cfg.duration_aux_dim,
        hidden_dim=cfg.duration_hidden_dim,
        layers=cfg.duration_layers,
        dropout=cfg.duration_dropout,
        speaker_dim=cfg.speaker_dim,
        speaker_fusion=cfg.duration_speaker_fusion,
        caption_dim=cfg.caption_dim_resolved,
        caption_fusion=cfg.duration_caption_fusion,
        caption_pooling=cfg.duration_caption_pooling,
        attention_heads=cfg.duration_attention_heads,
        norm_eps=cfg.norm_eps,
        architecture=cfg.duration_architecture,
        token_init_frames=cfg.duration_token_init_frames,
    )
    model.duration_predictor.load_state_dict(
        {
            k.removeprefix("duration_predictor."): v
            for k, v in weights.items()
            if k.startswith("duration_predictor.")
        }
    )
    del weights
    return (
        model.to(device=device, dtype=torch.bfloat16 if precision == "bf16" else torch.float32)
        .requires_grad_(False)
        .eval()
    )


def load_adapter(path, expected_stage: str, device="cpu"):
    from .palette import TopKSAE, VoiceResampler

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("stage") != expected_stage or payload.get("weight_mode") != "eval":
        raise ValueError(f"Expected an eval-mode {expected_stage} checkpoint")
    cls = VoiceResampler if expected_stage == "resampler" else TopKSAE
    adapter = cls(**payload["model_config"])
    adapter.load_state_dict(payload["model"])
    return adapter.to(device).eval(), payload
