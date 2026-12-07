"""Trainable voice-conditioning adapters for a frozen Irodori RF model."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class PerceiverBlock(nn.Module):
    def __init__(self, dim: int, heads: int, expansion: int = 2):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=0.0)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * expansion),
            nn.GELU(),
            nn.Linear(dim * expansion, dim),
        )

    def forward(self, queries, context, mask):
        normalized = self.context_norm(context)
        attended = self.attention(
            self.query_norm(queries),
            normalized,
            normalized,
            key_padding_mask=~mask,
            need_weights=False,
        )[0]
        queries = queries + attended
        return queries + self.ff(queries)


class VoiceResampler(nn.Module):
    """Compress post-refiner/post-norm tokens, including their leading mean token.

    Token zero starts at the original summary and gets a learned residual. It is
    included in the SAE, and retains the position used by duration prediction.
    """

    def __init__(self, dim: int = 768, num_tokens: int = 8, depth: int = 2, heads: int = 12):
        super().__init__()
        if min(dim, num_tokens, depth, heads) < 1 or dim % heads:
            raise ValueError("Positive dimensions required, and dim must be divisible by heads")
        self.config = {"dim": dim, "num_tokens": num_tokens, "depth": depth, "heads": heads}
        self.queries = nn.Parameter(torch.randn(num_tokens, dim) * 0.02)
        self.blocks = nn.ModuleList([PerceiverBlock(dim, heads) for _ in range(depth)])
        self.output_norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, dim)
        # Start close to mean-pooled conditioning without severing the gradient.
        nn.init.normal_(self.output.weight, std=0.002)
        nn.init.zeros_(self.output.bias)

    def forward(self, state: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if (
            state.ndim != 3
            or mask.shape != state.shape[:2]
            or state.shape[-1] != self.config["dim"]
        ):
            raise ValueError("Expected state (B,S,D) and mask (B,S) matching resampler dimensions")
        if mask.dtype != torch.bool or not mask.any(dim=1).all() or not mask[:, 0].all():
            raise ValueError("Every reference must have a valid leading summary token")
        # Masked values must not leak via NaNs or the residual summary.
        state = state.masked_fill(~mask[..., None], 0)
        queries = self.queries[None].expand(state.shape[0], -1, -1) + state[:, :1]
        for block in self.blocks:
            queries = block(queries, state, mask)
        return state[:, :1] + self.output(self.output_norm(queries))


class TopKSAE(nn.Module):
    """Global non-negative TopK SAE over all M*D conditioning coordinates.

    Decoder rows are unit-norm *in the forward pass*. Optimizer iterates are not
    mutated by a post-step normalization, which is important for ScheduleFree.
    With preserve_token_mean, both the encoder inputs and dictionary rows are
    centered across token slots. Decoding then needs the per-example mean.
    """

    def __init__(
        self,
        dim: int = 768,
        num_tokens: int = 8,
        features: int = 16384,
        k: int = 64,
        preserve_token_mean: bool = False,
    ):
        super().__init__()
        if min(dim, num_tokens, features, k) < 1 or k > features:
            raise ValueError("Require positive dimensions and 1 <= k <= features")
        if preserve_token_mean and num_tokens < 2:
            raise ValueError("Token residuals require at least two tokens")
        self.config = {"dim": dim, "num_tokens": num_tokens, "features": features, "k": k}
        self.preserve_token_mean = preserve_token_mean
        if preserve_token_mean:
            self.config["preserve_token_mean"] = True
        self.encoder = nn.Linear(dim * num_tokens, features)
        self.dictionary = nn.Parameter(torch.randn(features, dim * num_tokens))
        self.bias = nn.Parameter(torch.zeros(dim * num_tokens))
        with torch.no_grad():
            self.dictionary.copy_(self.decoder_rows())
            self.encoder.weight.copy_(self.dictionary)
            self.encoder.bias.zero_()

    def target_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.preserve_token_mean:
            return tokens - tokens.mean(dim=1, keepdim=True)
        return tokens

    def decoder_rows(self) -> torch.Tensor:
        rows = self.dictionary.reshape(-1, self.config["num_tokens"], self.config["dim"])
        return F.normalize(self.target_tokens(rows).flatten(1), dim=1)

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.encode_with_scores(tokens)[0]

    def encode_with_scores(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return main TopK features and pre-selection scores for training AuxK."""
        if tokens.ndim != 3 or tuple(tokens.shape[1:]) != (
            self.config["num_tokens"],
            self.config["dim"],
        ):
            raise ValueError("SAE token shape does not match configuration")
        scores = F.relu(self.encoder(self.target_tokens(tokens).flatten(1) - self.bias))
        values, indices = scores.topk(self.config["k"], dim=-1)
        return torch.zeros_like(scores).scatter(-1, indices, values), scores

    def decode(
        self, features: torch.Tensor, token_mean: torch.Tensor | None = None
    ) -> torch.Tensor:
        reconstruction = (features @ self.decoder_rows() + self.bias).reshape(
            -1, self.config["num_tokens"], self.config["dim"]
        )
        if self.preserve_token_mean:
            if token_mean is None or token_mean.shape != reconstruction[:, :1].shape:
                raise ValueError("Residual decoding needs the original token mean shaped (B, 1, D)")
            return self.target_tokens(reconstruction) + token_mean
        return reconstruction

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encode(tokens)
        mean = tokens.mean(1, keepdim=True) if self.preserve_token_mean else None
        return self.decode(features, mean), features


class PaletteAdapter(nn.Module):
    def __init__(self, resampler: VoiceResampler, sae: TopKSAE | None = None):
        super().__init__()
        if sae is not None and any(
            resampler.config[k] != sae.config[k] for k in ("dim", "num_tokens")
        ):
            raise ValueError("Resampler and SAE shapes differ")
        self.resampler, self.sae = resampler, sae

    def forward(self, state, mask, feature_edits: dict[int, float] | None = None):
        tokens = self.resampler(state, mask)
        if self.sae is not None:
            features = self.sae.encode(tokens)
            if feature_edits:
                features = features.clone()
                for index, value in feature_edits.items():
                    if not 0 <= index < self.sae.config["features"] or value < 0:
                        raise ValueError(
                            "Feature edits need a valid index and nonnegative activation"
                        )
                    features[:, index] = value
            mean = tokens.mean(1, keepdim=True) if self.sae.preserve_token_mean else None
            tokens = self.sae.decode(features, mean)
        elif feature_edits:
            raise ValueError("Feature edits require an SAE")
        return tokens, torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
