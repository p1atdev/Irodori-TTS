"""Krea 2-style Mean + PCA linear subspace sref generator."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class LinearSrefSpace:
    """Mean-anchored linear subspace speaker-reference generator.

    Parameters:
        mean: Anchor speaker tokens, shape ``(K, C)``.
        basis: Orthonormal principal directions, shape ``(D, K, C)``.
        sd: Standard deviation per principal component, shape ``(D,)``.
        explained_variance_ratio: Optional cumulative explained variance in ``[0, 1]``.
    """

    mean: np.ndarray
    basis: np.ndarray
    sd: np.ndarray
    explained_variance_ratio: float | None = None

    def __post_init__(self) -> None:
        self.mean = np.asarray(self.mean, dtype=np.float32)
        self.basis = np.asarray(self.basis, dtype=np.float32)
        self.sd = np.asarray(self.sd, dtype=np.float32)
        if self.mean.ndim != 2:
            raise ValueError(f"mean must have shape (K, C), got {self.mean.shape}")
        if self.basis.ndim != 3:
            raise ValueError(f"basis must have shape (D, K, C), got {self.basis.shape}")
        if self.sd.ndim != 1:
            raise ValueError(f"sd must have shape (D,), got {self.sd.shape}")
        if self.basis.shape[1:] != self.mean.shape:
            raise ValueError(
                f"basis token/dim {self.basis.shape[1:]} does not match mean {self.mean.shape}"
            )
        if self.basis.shape[0] != self.sd.shape[0]:
            raise ValueError(
                f"sd length {self.sd.shape[0]} does not match basis D={self.basis.shape[0]}"
            )

    @property
    def num_components(self) -> int:
        return int(self.basis.shape[0])

    @property
    def num_tokens(self) -> int:
        return int(self.mean.shape[0])

    @property
    def token_dim(self) -> int:
        return int(self.mean.shape[1])

    @classmethod
    def fit_pca(
        cls,
        representations: np.ndarray,
        *,
        num_components: int = 64,
    ) -> LinearSrefSpace:
        """Fit Mean + PCA subspace from character token tensors of shape (N, K, C)."""
        x = np.asarray(representations, dtype=np.float32)
        if x.ndim != 3:
            raise ValueError(f"Expected representations (N, K, C), got {x.shape}")
        n, k, c = x.shape
        if n < 2:
            raise ValueError(f"Need at least 2 samples to fit PCA, got {n}")
        d = min(int(num_components), n - 1, k * c)
        x_flat = x.reshape(n, k * c).astype(np.float64)
        mean_flat = x_flat.mean(axis=0)
        centered = x_flat - mean_flat[None, :]
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        total_var = float(np.sum(s**2))
        evr = float(np.sum(s[:d] ** 2) / total_var) if total_var > 0.0 else 0.0
        sd = (s[:d] / np.sqrt(float(n - 1))).astype(np.float32)
        basis = vt[:d].reshape(d, k, c).astype(np.float32)
        mean = mean_flat.reshape(k, c).astype(np.float32)
        return cls(mean=mean, basis=basis, sd=sd, explained_variance_ratio=evr)

    def sample_raw_eps(self, seed: int, *, sampling: str = "gaussian") -> np.ndarray:
        """Sample standardized coordinates ``eps = z / sd`` of shape ``(D,)``."""
        d = self.num_components
        rng = np.random.default_rng(int(seed))
        eps = rng.standard_normal(d).astype(np.float64)
        mode = str(sampling).strip().lower()
        if mode == "gaussian":
            return eps.astype(np.float32)
        if mode == "hypersphere":
            norm = float(np.linalg.norm(eps))
            if norm <= 1e-12:
                eps = np.ones(d, dtype=np.float64)
                norm = float(np.linalg.norm(eps))
            eps = eps * (np.sqrt(float(d)) / norm)
            return eps.astype(np.float32)
        raise ValueError(f"Unsupported sampling={sampling!r}. Expected 'gaussian' or 'hypersphere'.")

    def sample_z(self, seed: int, *, sampling: str = "gaussian") -> np.ndarray:
        """Sample PCA coefficients ``z = eps * sd`` of shape ``(D,)``."""
        return (self.sample_raw_eps(seed, sampling=sampling) * self.sd).astype(np.float32)

    def decode_z(self, z: np.ndarray, *, strength: float = 1.0) -> np.ndarray:
        """Reconstruct ``mean + strength * (z @ basis)`` with shape ``(K, C)``."""
        z_arr = np.asarray(z, dtype=np.float32)
        if z_arr.shape != (self.num_components,):
            raise ValueError(f"Expected z shape ({self.num_components},), got {z_arr.shape}")
        delta = np.tensordot(z_arr, self.basis, axes=(0, 0))
        return (self.mean + float(strength) * delta).astype(np.float32)

    def generate(
        self,
        seed: int,
        *,
        strength: float = 1.0,
        sampling: str = "gaussian",
    ) -> np.ndarray:
        """Generate speaker tokens ``(K, C)`` deterministically from an integer sref seed."""
        z = self.sample_z(seed, sampling=sampling)
        return self.decode_z(z, strength=strength)

    def generate_tensor(
        self,
        seed: int,
        *,
        strength: float = 1.0,
        sampling: str = "gaussian",
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Generate speaker tokens as a torch.Tensor of shape ``(1, K, C)``."""
        arr = self.generate(seed, strength=strength, sampling=sampling)
        return torch.from_numpy(arr).unsqueeze(0).to(device=device, dtype=dtype)

    def blend(
        self,
        seed_weights: Sequence[tuple[int, float]],
        *,
        strength: float = 1.0,
        sampling: str = "gaussian",
        preserve_norm: bool = False,
    ) -> np.ndarray:
        """Blend multiple sref seeds linearly in PCA coefficient space."""
        if not seed_weights:
            raise ValueError("seed_weights must be non-empty.")
        weights = np.array([float(w) for _, w in seed_weights], dtype=np.float64)
        w_sum = float(weights.sum())
        if abs(w_sum) <= 1e-12:
            raise ValueError("Sum of blend weights must be non-zero.")
        norm_weights = weights / w_sum
        if preserve_norm:
            l2_scale = float(np.sqrt(np.sum(norm_weights**2)))
            if l2_scale > 1e-12:
                norm_weights = norm_weights / l2_scale
        z_blend = np.zeros((self.num_components,), dtype=np.float64)
        for (seed, _), w in zip(seed_weights, norm_weights, strict=True):
            z_blend += w * self.sample_z(seed, sampling=sampling).astype(np.float64)
        return self.decode_z(z_blend.astype(np.float32), strength=strength)

    def project(self, tokens: np.ndarray) -> np.ndarray:
        """Project ``(K, C)`` tokens onto the D-dimensional basis, returning coefficients ``(D,)``."""
        arr = np.asarray(tokens, dtype=np.float32)
        if arr.shape != self.mean.shape:
            raise ValueError(f"Expected shape {self.mean.shape}, got {arr.shape}")
        delta = (arr - self.mean).reshape(-1)
        basis_flat = self.basis.reshape(self.num_components, -1)
        return (basis_flat @ delta).astype(np.float32)

    def project_and_reconstruct(self, tokens: np.ndarray) -> np.ndarray:
        """Project ``(K, C)`` tokens to D-dim PCA subspace and reconstruct back to ``(K, C)``."""
        coeffs = self.project(tokens)
        return self.decode_z(coeffs, strength=1.0)

    def save_npz(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        evr = (
            np.array(self.explained_variance_ratio, dtype=np.float32)
            if self.explained_variance_ratio is not None
            else np.array(np.nan, dtype=np.float32)
        )
        np.savez(
            out,
            mean=self.mean,
            basis=self.basis,
            sd=self.sd,
            explained_variance_ratio=evr,
        )
        return out

    @classmethod
    def load_npz(cls, path: Path | str) -> LinearSrefSpace:
        data = np.load(path)
        evr_raw = data["explained_variance_ratio"] if "explained_variance_ratio" in data else None
        evr = float(evr_raw) if evr_raw is not None and np.isfinite(float(evr_raw)) else None
        return cls(
            mean=data["mean"],
            basis=data["basis"],
            sd=data["sd"],
            explained_variance_ratio=evr,
        )
