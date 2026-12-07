"""Canonical Aligned Speaker Bottleneck (Stage 1 E2E model) for exp/003."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BottleneckConfig:
    num_chars: int = 928
    latent_dim: int = 64
    num_tokens: int = 32
    speaker_dim: int = 768
    hidden_dim_1: int = 512
    hidden_dim_2: int = 1024
    noise_std: float = 0.08
    code_init_std: float = 0.25
    out_init_std: float = 0.005
    use_rms_calibration: bool = True


def _inv_softplus(y: torch.Tensor, min_val: float = 1e-4) -> torch.Tensor:
    y_clamped = y.clamp_min(min_val)
    return torch.log(torch.expm1(y_clamped))


def compute_pca64_warmstart(
    features_768: np.ndarray,
    *,
    latent_dim: int = 64,
    target_rms: float = 0.25,
) -> tuple[np.ndarray, dict]:
    """Compute standardized PCA-D initialization scaled to target RMS from 768-d speaker vectors."""
    x = np.asarray(features_768, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D array (N, C), got {x.shape}")
    n, c = x.shape
    if n <= latent_dim:
        raise ValueError(f"Need N > latent_dim ({latent_dim}), got N={n}")
    if c < latent_dim:
        raise ValueError(f"Need feature dim >= latent_dim ({latent_dim}), got C={c}")

    mean = x.mean(axis=0, keepdims=True)
    centered = x - mean
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    total_var = float(np.sum(s**2))
    evr = float(np.sum(s[:latent_dim] ** 2) / total_var) if total_var > 0.0 else 0.0

    proj = centered @ vt[:latent_dim].T  # (N, D)
    comp_std = np.maximum(proj.std(axis=0, keepdims=True), 1e-6)
    u = (proj / comp_std) * float(target_rms)
    actual_rms = float(np.sqrt(np.mean(u**2)))
    if actual_rms > 1e-8:
        u = u * (float(target_rms) / actual_rms)

    meta = {
        "num_chars": int(n),
        "input_dim": int(c),
        "latent_dim": int(latent_dim),
        "explained_variance_ratio": round(evr, 4),
        "target_rms": float(target_rms),
        "actual_rms": round(float(np.sqrt(np.mean(u**2))), 6),
        "component_std_min": round(float(u.std(axis=0).min()), 6),
        "component_std_max": round(float(u.std(axis=0).max()), 6),
    }
    return u.astype(np.float32), meta


class CanonicalSpeakerBottleneck(nn.Module):
    """Learns a 64-d aligned continuous speaker space mapped to [K=32, 768] DiT speaker tokens."""

    def __init__(
        self,
        cfg: BottleneckConfig | None = None,
        *,
        mean_anchor: np.ndarray | torch.Tensor | None = None,
        code_init: np.ndarray | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else BottleneckConfig()

        self.char_codes = nn.Embedding(self.cfg.num_chars, self.cfg.latent_dim)
        if code_init is not None:
            init_t = torch.as_tensor(code_init, dtype=torch.float32)
            expected_shape = (self.cfg.num_chars, self.cfg.latent_dim)
            if tuple(init_t.shape) != expected_shape:
                raise ValueError(
                    f"code_init must have shape {expected_shape}, got {tuple(init_t.shape)}"
                )
            with torch.no_grad():
                self.char_codes.weight.copy_(init_t)
        else:
            nn.init.normal_(self.char_codes.weight, mean=0.0, std=self.cfg.code_init_std)

        anchor_tensor = torch.zeros(self.cfg.num_tokens, self.cfg.speaker_dim, dtype=torch.float32)
        if mean_anchor is not None:
            arr = torch.as_tensor(mean_anchor, dtype=torch.float32)
            if arr.shape != (self.cfg.num_tokens, self.cfg.speaker_dim):
                raise ValueError(
                    f"mean_anchor must have shape {(self.cfg.num_tokens, self.cfg.speaker_dim)}, got {tuple(arr.shape)}"
                )
            anchor_tensor.copy_(arr)
        self.mean_anchor = nn.Parameter(anchor_tensor)

        self.fc1 = nn.Linear(self.cfg.latent_dim, self.cfg.hidden_dim_1)
        self.ln1 = nn.LayerNorm(self.cfg.hidden_dim_1)
        self.fc2 = nn.Linear(self.cfg.hidden_dim_1, self.cfg.hidden_dim_2)
        self.ln2 = nn.LayerNorm(self.cfg.hidden_dim_2)
        self.fc_out = nn.Linear(
            self.cfg.hidden_dim_2,
            self.cfg.num_tokens * self.cfg.speaker_dim,
        )
        nn.init.normal_(self.fc_out.weight, mean=0.0, std=self.cfg.out_init_std)
        nn.init.zeros_(self.fc_out.bias)

        if self.cfg.use_rms_calibration:
            if mean_anchor is not None:
                init_rms = anchor_tensor.pow(2).mean(dim=-1).sqrt().clamp_min(0.1)
            else:
                init_rms = torch.full((self.cfg.num_tokens,), 0.707, dtype=torch.float32)
            self.rms_scale_logits = nn.Parameter(
                _inv_softplus(init_rms).view(1, self.cfg.num_tokens, 1)
            )
        else:
            self.register_parameter("rms_scale_logits", None)

    def target_token_rms(self) -> torch.Tensor | None:
        if self.rms_scale_logits is None:
            return None
        return F.softplus(self.rms_scale_logits)

    def decode(self, u: torch.Tensor) -> torch.Tensor:
        """Map latent codes ``(B, D)`` or ``(D,)`` to aligned speaker tokens ``(B, K, C)``."""
        squeeze = False
        if u.ndim == 1:
            u = u.unsqueeze(0)
            squeeze = True
        if u.ndim != 2 or u.shape[1] != self.cfg.latent_dim:
            raise ValueError(f"Expected latent u shape (B, {self.cfg.latent_dim}), got {tuple(u.shape)}")

        h = F.silu(self.ln1(self.fc1(u)))
        h = F.silu(self.ln2(self.fc2(h)))
        delta = self.fc_out(h).view(u.shape[0], self.cfg.num_tokens, self.cfg.speaker_dim)
        raw = self.mean_anchor.unsqueeze(0) + delta

        if self.rms_scale_logits is not None:
            raw_rms = raw.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            target_rms = F.softplus(self.rms_scale_logits)
            out = raw * (target_rms / raw_rms)
        else:
            out = raw

        return out[0] if squeeze else out

    def forward(
        self,
        char_indices: torch.Tensor,
        *,
        add_noise: bool = True,
        noise_std: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(speaker_tokens, clean_codes)`` for a batch of character indices."""
        u_clean = self.char_codes(char_indices)
        std = self.cfg.noise_std if noise_std is None else float(noise_std)
        if self.training and add_noise and std > 0.0:
            u_in = u_clean + std * torch.randn_like(u_clean)
        else:
            u_in = u_clean
        tokens = self.decode(u_in)
        return tokens, u_clean

    @torch.no_grad()
    def get_all_codes(self) -> np.ndarray:
        return self.char_codes.weight.detach().float().cpu().numpy()

    @torch.no_grad()
    def token_rms_summary(self, tokens: torch.Tensor) -> dict[str, float]:
        rms = tokens.detach().float().pow(2).mean(dim=-1).sqrt()  # (B, K)
        return {
            "tok0_rms": float(rms[:, 0].mean().item()),
            "body_rms_mean": float(rms[:, 1:].mean().item()),
            "body_rms_min": float(rms[:, 1:].min().item()),
            "body_rms_max": float(rms[:, 1:].max().item()),
        }

    def save_checkpoint(
        self,
        path: Path | str,
        *,
        char_groups: list[str],
        extra: dict | None = None,
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "full",
            "config": asdict(self.cfg),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "char_groups": list(char_groups),
            "extra": extra or {},
        }
        torch.save(payload, out)
        return out

    def save_decoder_only(
        self,
        path: Path | str,
        *,
        extra: dict | None = None,
    ) -> Path:
        """Save lightweight inference-only decoder weights (excluding char_codes table)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        decoder_state = {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if k != "char_codes.weight"
        }
        payload = {
            "format": "decoder_only",
            "config": asdict(self.cfg),
            "state_dict": decoder_state,
            "extra": extra or {},
        }
        torch.save(payload, out)
        return out

    @classmethod
    def load_checkpoint(
        cls,
        path: Path | str,
        *,
        device: str | torch.device = "cpu",
    ) -> tuple[CanonicalSpeakerBottleneck, list[str], dict]:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = BottleneckConfig(**payload["config"])
        model = cls(cfg=cfg)
        fmt = payload.get("format", "full")
        if fmt == "decoder_only":
            missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
            if unexpected or any(m != "char_codes.weight" for m in missing):
                raise RuntimeError(
                    f"Unexpected keys loading decoder_only checkpoint: missing={missing}, unexpected={unexpected}"
                )
        else:
            model.load_state_dict(payload["state_dict"])
        model.to(device=device)
        return model, list(payload.get("char_groups", [])), dict(payload.get("extra", {}))
