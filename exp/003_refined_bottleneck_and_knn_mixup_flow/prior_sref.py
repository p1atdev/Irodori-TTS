"""Stage 2 Priors on the aligned 64-d speaker bottleneck space (exp/003)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture

from model_sref import CanonicalSpeakerBottleneck


class BaseSrefPrior:
    """Common interface for deterministic seed -> 64-d latent -> (32, 768) speaker tokens."""

    prior_name: str = "base"

    def sample_u(self, seed: int, **kwargs) -> np.ndarray:
        raise NotImplementedError

    def blend_u(self, seed_weights: Sequence[tuple[int, float]], **kwargs) -> np.ndarray:
        if not seed_weights:
            raise ValueError("seed_weights must be non-empty.")
        weights = np.array([float(w) for _, w in seed_weights], dtype=np.float64)
        w_sum = float(weights.sum())
        if abs(w_sum) <= 1e-12:
            raise ValueError("Sum of blend weights must be non-zero.")
        norm_weights = weights / w_sum
        u_blend = None
        for (seed, _), w in zip(seed_weights, norm_weights, strict=True):
            u = self.sample_u(int(seed), **kwargs).astype(np.float64)
            u_blend = (w * u) if u_blend is None else (u_blend + w * u)
        assert u_blend is not None
        return u_blend.astype(np.float32)

    @torch.no_grad()
    def generate(
        self,
        seed: int,
        bottleneck: CanonicalSpeakerBottleneck,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        **kwargs,
    ) -> torch.Tensor:
        u = self.sample_u(seed, **kwargs)
        u_t = torch.from_numpy(u).unsqueeze(0).to(device=next(bottleneck.parameters()).device, dtype=torch.float32)
        tokens = bottleneck.decode(u_t)
        return tokens.to(device=device, dtype=dtype)

    @torch.no_grad()
    def blend(
        self,
        seed_weights: Sequence[tuple[int, float]],
        bottleneck: CanonicalSpeakerBottleneck,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        **kwargs,
    ) -> torch.Tensor:
        u = self.blend_u(seed_weights, **kwargs)
        u_t = torch.from_numpy(u).unsqueeze(0).to(device=next(bottleneck.parameters()).device, dtype=torch.float32)
        tokens = bottleneck.decode(u_t)
        return tokens.to(device=device, dtype=dtype)


class F0BalancedSpherePrior(BaseSrefPrior):
    """P1: Weighted Mean + PCA + hypersphere-normalized sampling in 64-d space."""

    prior_name = "f0_balanced_sphere"

    def __init__(self, mean: np.ndarray, basis: np.ndarray, sd: np.ndarray) -> None:
        self.mean = np.asarray(mean, dtype=np.float32)
        self.basis = np.asarray(basis, dtype=np.float32)
        self.sd = np.asarray(sd, dtype=np.float32)
        self.dim = int(self.mean.shape[0])

    @classmethod
    def fit(cls, codes: np.ndarray, weights: np.ndarray) -> F0BalancedSpherePrior:
        x = np.asarray(codes, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        mean = (w[:, None] * x).sum(axis=0)
        centered = x - mean[None, :]
        denom = max(1e-8, 1.0 - float(np.sum(w**2)))
        cov = (centered * w[:, None]).T @ centered / denom
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(-eigvals)
        eigvals = np.maximum(eigvals[order], 1e-10)
        basis = eigvecs[:, order].T
        sd = np.sqrt(eigvals)
        return cls(
            mean=mean.astype(np.float32),
            basis=basis.astype(np.float32),
            sd=sd.astype(np.float32),
        )

    def sample_u(self, seed: int, *, strength: float = 1.0) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        eps = rng.standard_normal(self.dim).astype(np.float64)
        norm = float(np.linalg.norm(eps))
        if norm <= 1e-12:
            eps = np.ones(self.dim, dtype=np.float64)
            norm = float(np.linalg.norm(eps))
        eps = eps * (math.sqrt(float(self.dim)) / norm)
        z = eps * self.sd.astype(np.float64)
        u = self.mean.astype(np.float64) + float(strength) * (z @ self.basis.astype(np.float64))
        return u.astype(np.float32)

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, mean=self.mean, basis=self.basis, sd=self.sd)
        return out

    @classmethod
    def load(cls, path: Path | str) -> F0BalancedSpherePrior:
        d = np.load(path)
        return cls(mean=d["mean"], basis=d["basis"], sd=d["sd"])


class F0BalancedGMMPrior(BaseSrefPrior):
    """P2: 4-band balanced Mixture of Gaussians in 64-d space."""

    prior_name = "f0_balanced_gmm"

    def __init__(
        self,
        band_weights: list[np.ndarray],
        band_means: list[np.ndarray],
        band_stds: list[np.ndarray],
    ) -> None:
        self.band_weights = [np.asarray(x, dtype=np.float32) for x in band_weights]
        self.band_means = [np.asarray(x, dtype=np.float32) for x in band_means]
        self.band_stds = [np.asarray(x, dtype=np.float32) for x in band_stds]
        self.num_bands = len(self.band_weights)
        self.dim = int(self.band_means[0].shape[1])

    @classmethod
    def fit(
        cls,
        codes: np.ndarray,
        band_indices: np.ndarray,
        *,
        num_bands: int = 4,
        components_per_band: int = 5,
        reg_covar: float = 1e-3,
        seed: int = 42,
    ) -> F0BalancedGMMPrior:
        x = np.asarray(codes, dtype=np.float64)
        b_idx = np.asarray(band_indices, dtype=np.int64)
        b_weights: list[np.ndarray] = []
        b_means: list[np.ndarray] = []
        b_stds: list[np.ndarray] = []
        for b in range(num_bands):
            sub = x[b_idx == b]
            if sub.shape[0] == 0:
                raise ValueError(f"Band {b} has no characters.")
            n_comp = min(int(components_per_band), max(1, sub.shape[0] // 8))
            gmm = GaussianMixture(
                n_components=n_comp,
                covariance_type="diag",
                reg_covar=reg_covar,
                n_init=5,
                max_iter=300,
                random_state=seed + b,
            )
            gmm.fit(sub)
            w = gmm.weights_.astype(np.float32)
            w = w / w.sum()
            b_weights.append(w)
            b_means.append(gmm.means_.astype(np.float32))
            b_stds.append(np.sqrt(np.maximum(gmm.covariances_, 1e-10)).astype(np.float32))
        return cls(b_weights, b_means, b_stds)

    def sample_u(self, seed: int, *, temperature: float = 1.0) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        band = int(rng.integers(0, self.num_bands))
        w = self.band_weights[band].astype(np.float64)
        w = w / w.sum()
        comp = int(rng.choice(len(w), p=w))
        eps = rng.standard_normal(self.dim).astype(np.float64)
        u = self.band_means[band][comp].astype(np.float64) + float(temperature) * (
            eps * self.band_stds[band][comp].astype(np.float64)
        )
        return u.astype(np.float32)

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"num_bands": np.array(self.num_bands, dtype=np.int64)}
        for b in range(self.num_bands):
            payload[f"weights_{b}"] = self.band_weights[b]
            payload[f"means_{b}"] = self.band_means[b]
            payload[f"stds_{b}"] = self.band_stds[b]
        np.savez(out, **payload)
        return out

    @classmethod
    def load(cls, path: Path | str) -> F0BalancedGMMPrior:
        d = np.load(path)
        nb = int(d["num_bands"])
        return cls(
            band_weights=[d[f"weights_{b}"] for b in range(nb)],
            band_means=[d[f"means_{b}"] for b in range(nb)],
            band_stds=[d[f"stds_{b}"] for b in range(nb)],
        )


def _sinusoidal_t_embed(t: torch.Tensor, dim: int = 128) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / float(max(1, half - 1))
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FlowResBlock(nn.Module):
    def __init__(self, width: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(width, width)
        self.t_proj = nn.Linear(width, width * 2)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.t_proj(t_emb).chunk(2, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        h = self.drop(F.silu(self.fc1(h)))
        h = self.fc2(h)
        return x + h


class FlowVelocityMLP(nn.Module):
    """Residual MLP predicting Rectified Flow velocity in 64-d latent space."""

    def __init__(
        self,
        dim: int = 64,
        width: int = 256,
        num_blocks: int = 3,
        t_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.t_dim = t_dim
        self.dropout = float(dropout)
        self.t_mlp = nn.Sequential(
            nn.Linear(t_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.in_proj = nn.Linear(dim, width)
        self.blocks = nn.ModuleList([FlowResBlock(width, dropout=self.dropout) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(width)
        self.out_proj = nn.Linear(width, dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.t_mlp(_sinusoidal_t_embed(t, self.t_dim))
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h, t_emb)
        return self.out_proj(F.silu(self.out_norm(h)))


def build_intra_band_knn_table(
    z_data: np.ndarray,
    band_indices: np.ndarray,
    *,
    k: int = 6,
) -> np.ndarray:
    """For each character i, find top-k nearest neighbors within the same F0 band (excluding i)."""
    z = np.asarray(z_data, dtype=np.float64)
    bands = np.asarray(band_indices, dtype=np.int64)
    n = z.shape[0]
    if bands.shape[0] != n:
        raise ValueError(f"Mismatched lengths: z_data={n}, band_indices={bands.shape[0]}")

    min_band_size = min(int(np.sum(bands == b)) for b in np.unique(bands))
    if min_band_size < 2:
        raise ValueError("Every F0 band must contain at least 2 characters for intra-band kNN.")
    k_eff = min(int(k), min_band_size - 1)
    knn_table = np.zeros((n, k_eff), dtype=np.int64)

    for b in np.unique(bands):
        members = np.where(bands == b)[0]
        sub = z[members]  # (M, D)
        diff = sub[:, None, :] - sub[None, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dists, float("inf"))
        nn_local = np.argsort(dists, axis=1)[:, :k_eff]
        knn_table[members] = members[nn_local]
    return knn_table


def sample_knn_mixup_batch(
    z_t: torch.Tensor,
    probs: torch.Tensor,
    knn_table: torch.Tensor,
    *,
    batch_size: int,
    beta_alpha: float = 2.0,
    sigma_mix: float = 0.0,
) -> torch.Tensor:
    """Sample F0-balanced intra-band kNN-Mixup targets x1 = (1-lam)*z_i + lam*z_j + noise."""
    device = z_t.device
    idx_i = torch.multinomial(probs, batch_size, replacement=True)
    k = knn_table.shape[1]
    nn_slot = torch.randint(0, k, (batch_size,), device=device)
    idx_j = knn_table[idx_i, nn_slot]

    beta_dist = torch.distributions.Beta(
        torch.tensor(float(beta_alpha), device=device, dtype=torch.float32),
        torch.tensor(float(beta_alpha), device=device, dtype=torch.float32),
    )
    lam = beta_dist.sample((batch_size, 1))
    x1 = (1.0 - lam) * z_t[idx_i] + lam * z_t[idx_j]
    if sigma_mix > 0.0:
        x1 = x1 + float(sigma_mix) * torch.randn_like(x1)
    return x1


class F0BalancedFlowPrior(BaseSrefPrior):
    """P3: Continuous invertible F0-balanced Rectified Flow Matching Prior in 64-d space."""

    prior_name = "f0_balanced_flow"

    def __init__(
        self,
        velocity_net: FlowVelocityMLP,
        u_mean: np.ndarray,
        u_std: np.ndarray,
        *,
        num_ode_steps: int = 24,
        solver: str = "heun",
        prior_name: str = "f0_balanced_flow",
    ) -> None:
        self.net = velocity_net.eval()
        self.u_mean = np.asarray(u_mean, dtype=np.float32)
        self.u_std = np.asarray(u_std, dtype=np.float32)
        self.dim = int(self.u_mean.shape[0])
        self.num_ode_steps = int(num_ode_steps)
        self.solver = solver
        self.prior_name = prior_name

    @torch.no_grad()
    def sample_u(
        self,
        seed: int,
        *,
        temperature: float = 1.0,
        num_steps: int | None = None,
    ) -> np.ndarray:
        device = next(self.net.parameters()).device
        rng = np.random.default_rng(int(seed))
        x = torch.from_numpy(
            (rng.standard_normal(self.dim) * float(temperature)).astype(np.float32)
        ).unsqueeze(0).to(device)
        steps = self.num_ode_steps if num_steps is None else int(num_steps)
        dt = 1.0 / float(steps)

        for i in range(steps):
            t0 = torch.full((1,), float(i) * dt, device=device, dtype=torch.float32)
            v0 = self.net(x, t0)
            if self.solver == "heun":
                x_euler = x + dt * v0
                t1 = torch.full((1,), float(i + 1) * dt, device=device, dtype=torch.float32)
                v1 = self.net(x_euler, t1)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x + dt * v0

        x_np = x[0].cpu().numpy()
        return (x_np * self.u_std + self.u_mean).astype(np.float32)

    def save(self, path: Path | str, *, extra: dict | None = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "prior_name": self.prior_name,
            "dim": self.dim,
            "width": self.net.in_proj.out_features,
            "num_blocks": len(self.net.blocks),
            "t_dim": self.net.t_dim,
            "dropout": self.net.dropout,
            "num_ode_steps": self.num_ode_steps,
            "solver": self.solver,
            "u_mean": self.u_mean,
            "u_std": self.u_std,
            "state_dict": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
            "extra": extra or {},
        }
        torch.save(payload, out)
        return out

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        device: str | torch.device = "cpu",
    ) -> F0BalancedFlowPrior:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        net = FlowVelocityMLP(
            dim=int(payload["dim"]),
            width=int(payload["width"]),
            num_blocks=int(payload["num_blocks"]),
            t_dim=int(payload["t_dim"]),
            dropout=float(payload.get("dropout", 0.0)),
        )
        net.load_state_dict(payload["state_dict"])
        net.to(device).eval()
        return cls(
            velocity_net=net,
            u_mean=payload["u_mean"],
            u_std=payload["u_std"],
            num_ode_steps=int(payload["num_ode_steps"]),
            solver=str(payload.get("solver", "heun")),
            prior_name=str(payload.get("prior_name", "f0_balanced_flow")),
        )
