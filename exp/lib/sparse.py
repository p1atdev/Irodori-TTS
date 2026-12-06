"""Sparse coding, TopK SAE, and end-to-end sparse speaker factorization modules."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.optimize import nnls
from torch import nn
from torch.nn import functional as F


def topk_mask(x: torch.Tensor, k: int) -> torch.Tensor:
    """Keep top-k non-negative entries along the last dimension."""
    pos = F.relu(x)
    if k >= pos.shape[-1]:
        return pos
    values, indices = pos.topk(k, dim=-1)
    return torch.zeros_like(pos).scatter(-1, indices, values)


def topk_ste(logits: torch.Tensor, k: int, negative_slope: float = 1.0) -> torch.Tensor:
    """Non-negative TopK with straight-through gradient so support can adapt.

    Forward: exact k-sparse non-negative activation `topk(relu(logits), k)`.
    Backward: straight-through gradient with `negative_slope` for non-positive
    logits (default 1.0 = full unbiased gradient so zero-initialized or dormant
    atoms aligned with the residual can enter the support immediately).
    """
    sparse = topk_mask(logits, k)
    if negative_slope == 1.0:
        ste_base = logits
    else:
        ste_base = F.leaky_relu(logits, negative_slope=negative_slope)
    return ste_base + (sparse - ste_base).detach()


class DenseWCBank(nn.Module):
    """Shared linear basis W (T, R, D) and per-character dense codes C (N, R)."""

    def __init__(
        self,
        num_characters: int,
        *,
        tokens: int = 8,
        code_dim: int = 128,
        speaker_dim: int = 768,
        init_std: float = 0.02,
        seed: int = 20261206,
        frozen_basis: torch.Tensor | None = None,
        frozen_bias: torch.Tensor | None = None,
        use_bias: bool = True,
    ):
        super().__init__()
        self.tokens = tokens
        self.code_dim = code_dim
        self.speaker_dim = speaker_dim
        self.use_bias = use_bias
        rng = torch.Generator().manual_seed(seed)
        shape = (tokens, code_dim, speaker_dim)
        if frozen_basis is None:
            w = torch.randn(shape, generator=rng) / math.sqrt(code_dim)
            self.basis = nn.Parameter(w)
        else:
            if tuple(frozen_basis.shape) != shape:
                raise ValueError(f"Expected frozen_basis shape {shape}, got {tuple(frozen_basis.shape)}")
            self.register_buffer("basis", frozen_basis.clone().float())

        if use_bias:
            if frozen_bias is None:
                self.bias = nn.Parameter(torch.zeros(tokens, speaker_dim))
            else:
                self.register_buffer("bias", frozen_bias.clone().float())
        else:
            self.register_buffer("bias", torch.zeros(tokens, speaker_dim))

        # Separate Parameters so AdamW state only advances for sampled characters.
        self.codes = nn.ParameterList(
            [nn.Parameter(torch.randn(code_dim, generator=rng) * init_std) for _ in range(num_characters)]
        )

    def code_matrix(self, indices: list[int] | range | None = None) -> torch.Tensor:
        if indices is None:
            indices = range(len(self.codes))
        return torch.stack([self.codes[i] for i in indices])

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        return torch.einsum("br,trd->btd", codes, self.basis) + self.bias[None]

    def forward(self, indices: list[int] | range) -> torch.Tensor:
        return self.decode_codes(self.code_matrix(indices))


class SparseDictionaryBank(nn.Module):
    """End-to-end sparse non-negative speaker factorization directly on frozen DiT losses.

    Each character has raw logits `u_i in R^F` mapped to a k-sparse non-negative
    code `z_i = TopK(ReLU(u_i), k)` (with STE during optimization so support can adapt),
    decoded through unit-norm dictionary atoms into `(T, D)` speaker tokens:

        tokens = (z_i @ D_unit) @ W_proj + bias   (if bottleneck_dim is set)
        or
        tokens = einsum('bf,tfd->btd', z_i, D_unit) + bias

    Normalizing dictionary atoms in forward prevents scale-ambiguity collapse while
    keeping every feature's magnitude directly comparable for editing.
    """

    def __init__(
        self,
        num_characters: int,
        *,
        tokens: int = 8,
        features: int = 512,
        k: int = 16,
        speaker_dim: int = 768,
        bottleneck_dim: int | None = 128,
        init_std: float = 0.05,
        init_mode: str = "positive",
        use_bias: bool = True,
        ste_negative_slope: float = 1.0,
        seed: int = 20261206,
        frozen_dict: torch.Tensor | None = None,
        frozen_proj: torch.Tensor | None = None,
        frozen_bias: torch.Tensor | None = None,
    ):
        super().__init__()
        self.tokens = tokens
        self.features = features
        self.k = k
        self.speaker_dim = speaker_dim
        self.bottleneck_dim = bottleneck_dim
        self.use_bias = use_bias
        self.ste_negative_slope = ste_negative_slope
        rng = torch.Generator().manual_seed(seed)

        if bottleneck_dim is not None:
            dict_shape = (features, bottleneck_dim)
            proj_shape = (tokens, bottleneck_dim, speaker_dim)
            if frozen_dict is None:
                d = torch.randn(dict_shape, generator=rng)
                self.dictionary = nn.Parameter(F.normalize(d, dim=1))
            else:
                if tuple(frozen_dict.shape) != dict_shape:
                    raise ValueError(f"Expected frozen_dict {dict_shape}, got {tuple(frozen_dict.shape)}")
                self.register_buffer("dictionary", frozen_dict.clone().float())

            if frozen_proj is None:
                p = torch.randn(proj_shape, generator=rng) / math.sqrt(bottleneck_dim)
                self.proj = nn.Parameter(p)
            else:
                if tuple(frozen_proj.shape) != proj_shape:
                    raise ValueError(f"Expected frozen_proj {proj_shape}, got {tuple(frozen_proj.shape)}")
                self.register_buffer("proj", frozen_proj.clone().float())
        else:
            dict_shape = (features, tokens * speaker_dim)
            if frozen_dict is None:
                d = torch.randn(dict_shape, generator=rng)
                self.dictionary = nn.Parameter(F.normalize(d, dim=1))
            else:
                if tuple(frozen_dict.shape) != dict_shape:
                    raise ValueError(f"Expected frozen_dict {dict_shape}, got {tuple(frozen_dict.shape)}")
                self.register_buffer("dictionary", frozen_dict.clone().float())
            self.proj = None

        if use_bias:
            if frozen_bias is None:
                self.bias = nn.Parameter(torch.zeros(tokens, speaker_dim))
            else:
                self.register_buffer("bias", frozen_bias.clone().float())
        else:
            self.register_buffer("bias", torch.zeros(tokens, speaker_dim))

        if init_mode == "zero":
            init_fn = lambda: torch.zeros(features)
        elif init_mode == "positive":
            init_fn = lambda: torch.rand(features, generator=rng) * init_std + 0.01
        else:
            raise ValueError(f"Unknown init_mode: {init_mode}")

        self.logits = nn.ParameterList([nn.Parameter(init_fn()) for _ in range(num_characters)])

    def unit_dictionary(self) -> torch.Tensor:
        return F.normalize(self.dictionary, dim=1, eps=1e-8)

    def sparse_codes(
        self,
        indices: list[int] | range | None = None,
        *,
        ste: bool = True,
        k_override: int | None = None,
    ) -> torch.Tensor:
        if indices is None:
            indices = range(len(self.logits))
        raw = torch.stack([self.logits[i] for i in indices])
        active_k = self.k if k_override is None else int(k_override)
        if ste and self.training:
            return topk_ste(raw, active_k, negative_slope=self.ste_negative_slope)
        return topk_mask(raw, active_k)

    def decode_sparse(self, z: torch.Tensor) -> torch.Tensor:
        d = self.unit_dictionary()
        if self.bottleneck_dim is not None:
            code = z @ d
            return torch.einsum("br,trd->btd", code, self.proj) + self.bias[None]
        flat = z @ d
        return flat.reshape(z.shape[0], self.tokens, self.speaker_dim) + self.bias[None]

    def forward(self, indices: list[int] | range, *, k_override: int | None = None) -> torch.Tensor:
        return self.decode_sparse(self.sparse_codes(indices, ste=self.training, k_override=k_override))


class MatryoshkaSparseDictionaryBank(SparseDictionaryBank):
    """Hierarchical 2-level sparse speaker dictionary (Macro Palette + Fine Identity).

    Partitions features `0..F-1` into:
      - Macro palette `0..macro_features-1`: strictly `k_macro` active features (coarse voice axes)
      - Fine palette `macro_features..F-1`: strictly `k_fine` active features (residual speaker identity)

    `forward_nested` returns `(tokens_coarse, tokens_full)` so training supervises BOTH the
    coarse `k_macro`-sparse reconstruction and the full `(k_macro + k_fine)`-sparse reconstruction.
    """

    def __init__(
        self,
        num_characters: int,
        *,
        tokens: int = 8,
        features: int = 512,
        macro_features: int = 64,
        k_macro: int = 8,
        k_fine: int = 24,
        speaker_dim: int = 768,
        bottleneck_dim: int | None = 192,
        init_mode: str = "zero",
        use_bias: bool = False,
        ste_negative_slope: float = 1.0,
        seed: int = 20261206,
        frozen_dict: torch.Tensor | None = None,
        frozen_proj: torch.Tensor | None = None,
        frozen_bias: torch.Tensor | None = None,
    ):
        if not (1 <= k_macro <= macro_features < features and 1 <= k_fine <= features - macro_features):
            raise ValueError("Invalid Matryoshka feature partition or k settings")
        super().__init__(
            num_characters,
            tokens=tokens,
            features=features,
            k=k_macro + k_fine,
            speaker_dim=speaker_dim,
            bottleneck_dim=bottleneck_dim,
            init_mode=init_mode,
            use_bias=use_bias,
            ste_negative_slope=ste_negative_slope,
            seed=seed,
            frozen_dict=frozen_dict,
            frozen_proj=frozen_proj,
            frozen_bias=frozen_bias,
        )
        self.macro_features = macro_features
        self.k_macro = k_macro
        self.k_fine = k_fine

    def nested_sparse_codes(
        self,
        indices: list[int] | range | None = None,
        *,
        ste: bool = True,
        k_macro_override: int | None = None,
        k_fine_override: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if indices is None:
            indices = range(len(self.logits))
        raw = torch.stack([self.logits[i] for i in indices])
        km = self.k_macro if k_macro_override is None else int(k_macro_override)
        kf = self.k_fine if k_fine_override is None else int(k_fine_override)
        raw_macro = raw[:, : self.macro_features]
        raw_fine = raw[:, self.macro_features :]
        if ste and self.training:
            z_macro = topk_ste(raw_macro, km, negative_slope=self.ste_negative_slope)
            z_fine = topk_ste(raw_fine, kf, negative_slope=self.ste_negative_slope)
        else:
            z_macro = topk_mask(raw_macro, km)
            z_fine = topk_mask(raw_fine, kf)
        z_coarse = torch.cat([z_macro, torch.zeros_like(z_fine)], dim=-1)
        z_full = torch.cat([z_macro, z_fine], dim=-1)
        return z_coarse, z_full

    def forward_nested(
        self,
        indices: list[int] | range,
        *,
        k_macro_override: int | None = None,
        k_fine_override: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_coarse, z_full = self.nested_sparse_codes(
            indices, ste=self.training, k_macro_override=k_macro_override, k_fine_override=k_fine_override
        )
        return self.decode_sparse(z_coarse), self.decode_sparse(z_full)


class CodeTopKSAE(nn.Module):
    """Clean TopK SAE for 1D character codes with optional AuxK dead-feature revival."""

    def __init__(self, dim: int, features: int, k: int, *, seed: int = 20261206):
        super().__init__()
        self.dim = dim
        self.features = features
        self.k = k
        rng = torch.Generator().manual_seed(seed)
        self.encoder = nn.Linear(dim, features)
        self.dictionary = nn.Parameter(torch.randn(features, dim, generator=rng))
        self.bias = nn.Parameter(torch.zeros(dim))
        with torch.no_grad():
            self.dictionary.copy_(self.decoder_rows())
            self.encoder.weight.copy_(self.dictionary)
            self.encoder.bias.zero_()

    def decoder_rows(self) -> torch.Tensor:
        return F.normalize(self.dictionary, dim=1, eps=1e-8)

    def encode_with_scores(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = F.relu(self.encoder(x - self.bias))
        values, indices = scores.topk(self.k, dim=-1)
        z = torch.zeros_like(scores).scatter(-1, indices, values)
        return z, scores

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_with_scores(x)[0]

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.decoder_rows() + self.bias

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z


@torch.no_grad()
def sparse_encode_iht_nnls(
    targets: torch.Tensor,
    dictionary: torch.Tensor,
    bias: torch.Tensor,
    k: int,
    *,
    metric_matrix: torch.Tensor | None = None,
    iht_steps: int = 80,
    init_z: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast inference-time k-sparse non-negative coding via IHT + exact NNLS polish.

    Solves min_{z >= 0, ||z||_0 <= k} ||M (D^T z - (x - b))||_2^2 for each sample.
    When `metric_matrix` M is provided (e.g., W flattened to (T*D, R) or its R x R
    Cholesky factor), minimizes exact token-space reconstruction error instead of
    isotropic code-space MSE.
    """
    device = targets.device
    x_centered = (targets - bias[None]).double()  # (N, R)
    D = F.normalize(dictionary.double(), dim=1, eps=1e-8)  # (F, R)

    if metric_matrix is not None:
        # metric_matrix: (P, R) such that token_error = ||(c_hat - c) @ M^T||^2
        M = metric_matrix.double().to(device)
        D_eff = D @ M.T  # (F, P)
        X_eff = x_centered @ M.T  # (N, P)
    else:
        D_eff = D
        X_eff = x_centered

    # Normalize step size using top singular value of D_eff
    gram_eig = torch.linalg.matrix_norm(D_eff, ord=2).item() ** 2
    step_size = 0.95 / max(gram_eig, 1e-8)

    if init_z is not None:
        z = topk_mask(init_z.double(), k)
    else:
        z = torch.zeros(targets.shape[0], D.shape[0], dtype=torch.float64, device=device)

    # Projected iterative hard thresholding (non-negative IHT) to discover support
    for _ in range(iht_steps):
        residual = X_eff - z @ D_eff  # (N, P)
        grad = residual @ D_eff.T  # (N, F)
        z = topk_mask(z + step_size * grad, k)

    # Exact NNLS polish on each sample's active support (<= k atoms)
    D_np = D_eff.cpu().numpy()
    X_np = X_eff.cpu().numpy()
    z_np = z.cpu().numpy()
    polished = np.zeros_like(z_np)
    for i in range(len(X_np)):
        support = np.flatnonzero(z_np[i] > 0)
        if len(support) == 0:
            # Fallback to top-k correlation support
            corr = D_np @ X_np[i]
            support = np.argsort(-corr)[:k]
        A = D_np[support].T  # (P, |S|)
        coeffs, _ = nnls(A, X_np[i])
        polished[i, support] = coeffs

    return torch.from_numpy(polished).to(device=device, dtype=targets.dtype)


@torch.no_grad()
def sparse_encode_nnomp(
    targets: torch.Tensor,
    dictionary: torch.Tensor,
    bias: torch.Tensor,
    k: int,
    *,
    metric_matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    """Non-Negative Orthogonal Matching Pursuit (NN-OMP) with optional metric weighting.

    Greedily selects up to `k` positively correlated atoms, updating exact NNLS
    coefficients at every step so residual decreases monotonically and exact
    sparse supports are recovered reliably.
    """
    device = targets.device
    x_centered = (targets - bias[None]).double()  # (N, R)
    D = F.normalize(dictionary.double(), dim=1, eps=1e-8)  # (F, R)

    if metric_matrix is not None:
        M = metric_matrix.double().to(device)
        D_eff = D @ M.T  # (F, P)
        X_eff = x_centered @ M.T  # (N, P)
    else:
        D_eff = D
        X_eff = x_centered

    D_np = D_eff.cpu().numpy()  # (F, P)
    atom_norms = np.linalg.norm(D_np, axis=1).clip(min=1e-12)
    D_unit = D_np / atom_norms[:, None]
    X_np = X_eff.cpu().numpy()  # (N, P)

    out = np.zeros((len(X_np), len(D_np)), dtype=np.float64)
    for i, target in enumerate(X_np):
        support: list[int] = []
        residual = target.copy()
        coeffs = np.empty(0, dtype=np.float64)
        for _ in range(k):
            corr = D_unit @ residual
            if support:
                corr[support] = -np.inf
            best = int(np.argmax(corr))
            if not np.isfinite(corr[best]) or corr[best] <= 1e-10:
                break
            support.append(best)
            A = D_np[support].T  # (P, |S|)
            coeffs, _ = nnls(A, target)
            residual = target - A @ coeffs
            if float(np.dot(residual, residual)) <= 1e-18:
                break
        if support:
            out[i, support] = coeffs

    return torch.from_numpy(out).to(device=device, dtype=targets.dtype)


def fit_code_topk_sae(
    train_codes: torch.Tensor,
    val_codes: torch.Tensor,
    *,
    features: int,
    k: int,
    steps: int = 4000,
    batch_size: int = 16,
    lr: float = 5e-4,
    eval_every: int = 200,
    seed: int = 20261206,
) -> tuple[CodeTopKSAE, dict]:
    """Fit a CodeTopKSAE with RAdamScheduleFree on `train_codes`, selecting best step on `val_codes`."""
    from schedulefree import RAdamScheduleFree

    device = train_codes.device
    dim = train_codes.shape[-1]
    sae = CodeTopKSAE(dim=dim, features=features, k=k, seed=seed).to(device)
    sae.bias.requires_grad_(False).copy_(train_codes.mean(dim=0))

    opt = RAdamScheduleFree(
        [p for p in sae.parameters() if p.requires_grad], lr=lr, weight_decay=0.0, foreach=False
    )
    rng = torch.Generator(device=device).manual_seed(seed + 10)
    best_val, best_step, best_state = float("inf"), 0, None

    opt.train()
    sae.train()
    for step in range(1, steps + 1):
        idx = torch.randint(len(train_codes), (batch_size,), generator=rng, device=device)
        batch = train_codes[idx]
        opt.zero_grad(set_to_none=True)
        recon, _ = sae(batch)
        loss = F.mse_loss(recon, batch)
        loss.backward()
        opt.step()

        if step % eval_every == 0 or step == steps:
            opt.eval()
            sae.eval()
            with torch.no_grad():
                v_recon, _ = sae(val_codes)
                v_loss = F.mse_loss(v_recon, val_codes).item()
            if v_loss < best_val:
                best_val, best_step = v_loss, step
                best_state = {k_: v_.detach().cpu().clone() for k_, v_ in sae.state_dict().items()}
            sae.train()
            opt.train()

    sae.load_state_dict(best_state)
    sae.eval()
    return sae, {"best_step": best_step, "best_val_loss": best_val}
