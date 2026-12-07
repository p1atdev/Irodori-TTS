#!/usr/bin/env python3
"""Stage 2 (exp/003): Fit & train 4 F0-balanced Priors (GMM, Flow-0.20, Flow-0.50, kNN-Mixup Flow)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from exp.lib.eval_sref import EVAL_SREF_SEEDS, F0_BANDS
from exp.lib.paths import OUTPUTS_ROOT
from model_sref import CanonicalSpeakerBottleneck
from prior_sref import (
    F0BalancedFlowPrior,
    F0BalancedGMMPrior,
    FlowVelocityMLP,
    build_intra_band_knn_table,
    sample_knn_mixup_batch,
)

OUT_DIR = OUTPUTS_ROOT / "003_refined_bottleneck_and_knn_mixup_flow"
STAGE1_CKPT = OUT_DIR / "stage1" / "decoder_and_codes.pt"
F0_JSON = OUTPUTS_ROOT / "002_aligned_bottleneck_and_flow_prior" / "train_char_f0.json"
PRIORS_DIR = OUT_DIR / "priors"


def compute_nn_stats(samples: np.ndarray, ref_codes: np.ndarray) -> dict[str, float]:
    """Compute nearest-neighbor and 2nd-NN Euclidean distances from samples to training codes."""
    diff = samples[:, None, :] - ref_codes[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    sorted_d = np.sort(dists, axis=1)
    d1 = sorted_d[:, 0]
    d2 = sorted_d[:, 1]
    ratio = d1 / np.maximum(d2, 1e-8)
    return {
        "nn1_dist_mean": round(float(d1.mean()), 4),
        "nn1_dist_min": round(float(d1.min()), 4),
        "nn1_dist_max": round(float(d1.max()), 4),
        "nn2_dist_mean": round(float(d2.mean()), 4),
        "nn1_over_nn2_mean": round(float(ratio.mean()), 4),
    }


def compute_train_self_nn_stats(codes: np.ndarray) -> dict[str, float]:
    diff = codes[:, None, :] - codes[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dists, float("inf"))
    sorted_d = np.sort(dists, axis=1)
    d1 = sorted_d[:, 0]
    d2 = sorted_d[:, 1]
    return {
        "train_nn1_mean": round(float(d1.mean()), 4),
        "train_nn1_min": round(float(d1.min()), 4),
        "train_nn1_max": round(float(d1.max()), 4),
        "train_nn1_over_nn2_mean": round(float((d1 / np.maximum(d2, 1e-8)).mean()), 4),
    }


def train_flow_prior(
    codes: np.ndarray,
    weights: np.ndarray,
    *,
    prior_name: str,
    band_indices: np.ndarray | None = None,
    use_knn_mixup: bool = False,
    knn_k: int = 6,
    beta_alpha: float = 2.0,
    steps: int = 8000,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    dropout: float = 0.1,
    smooth_nn_frac: float = 0.15,
    width: int = 256,
    num_blocks: int = 3,
    seed: int = 42,
    device: torch.device,
) -> tuple[F0BalancedFlowPrior, dict]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    w = weights.astype(np.float64) / weights.sum()
    u_mean = (w[:, None] * codes.astype(np.float64)).sum(axis=0)
    u_var = (w[:, None] * ((codes.astype(np.float64) - u_mean[None, :]) ** 2)).sum(axis=0)
    u_std = np.sqrt(np.maximum(u_var, 1e-6))
    z_data = ((codes.astype(np.float64) - u_mean[None, :]) / u_std[None, :]).astype(np.float32)

    z_t = torch.from_numpy(z_data).to(device)
    dists = torch.cdist(z_t, z_t)
    dists.fill_diagonal_(1e9)
    nn_dist_mean = float(dists.min(dim=1).values.mean().item())
    dim = codes.shape[1]
    sigma_smooth = float(smooth_nn_frac * nn_dist_mean / math.sqrt(float(dim)))

    knn_tensor: torch.Tensor | None = None
    if use_knn_mixup:
        if band_indices is None:
            raise ValueError("band_indices must be provided when use_knn_mixup=True.")
        knn_np = build_intra_band_knn_table(z_data, band_indices, k=knn_k)
        knn_tensor = torch.from_numpy(knn_np).to(device=device, dtype=torch.long)

    net = FlowVelocityMLP(
        dim=dim,
        width=width,
        num_blocks=num_blocks,
        t_dim=128,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-5)

    probs = torch.from_numpy(w.astype(np.float32)).to(device)
    losses: list[float] = []
    net.train()
    for _ in range(1, steps + 1):
        if use_knn_mixup:
            assert knn_tensor is not None
            x1 = sample_knn_mixup_batch(
                z_t,
                probs,
                knn_tensor,
                batch_size=batch_size,
                beta_alpha=beta_alpha,
                sigma_mix=sigma_smooth,
            )
        else:
            idx = torch.multinomial(probs, batch_size, replacement=True)
            x1 = z_t[idx]
            if sigma_smooth > 0.0:
                x1 = x1 + sigma_smooth * torch.randn_like(x1)

        x0 = torch.randn_like(x1)
        t = (
            torch.arange(batch_size, device=device, dtype=torch.float32)
            + torch.rand(batch_size, device=device)
        ) / float(batch_size)
        t = t[torch.randperm(batch_size, device=device)]
        xt = (1.0 - t[:, None]) * x0 + t[:, None] * x1
        v_target = x1 - x0

        v_pred = net(xt, t)
        loss = F.mse_loss(v_pred, v_target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.item()))

    prior = F0BalancedFlowPrior(
        velocity_net=net.eval(),
        u_mean=u_mean.astype(np.float32),
        u_std=u_std.astype(np.float32),
        num_ode_steps=24,
        solver="heun",
        prior_name=prior_name,
    )
    meta = {
        "prior_name": prior_name,
        "use_knn_mixup": use_knn_mixup,
        "knn_k": int(knn_k) if use_knn_mixup else None,
        "beta_alpha": float(beta_alpha) if use_knn_mixup else None,
        "steps": int(steps),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "dropout": float(dropout),
        "width": int(width),
        "num_blocks": int(num_blocks),
        "nn_dist_mean_stdspace": round(nn_dist_mean, 4),
        "smooth_nn_frac": float(smooth_nn_frac),
        "sigma_smooth": round(sigma_smooth, 5),
        "init_loss_mean": round(float(np.mean(losses[:50])), 5),
        "final_loss_mean": round(float(np.mean(losses[-100:])), 5),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return prior, meta


def run_stage2(
    *,
    stage1_ckpt: Path = STAGE1_CKPT,
    f0_json: Path = F0_JSON,
    priors_dir: Path = PRIORS_DIR,
    gmm_components: int = 5,
    seed: int = 42,
) -> dict:
    priors_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bottleneck, char_groups, _ = CanonicalSpeakerBottleneck.load_checkpoint(
        stage1_ckpt, device="cpu"
    )
    codes = bottleneck.get_all_codes()
    f0_data = json.loads(f0_json.read_text())["characters"]
    band_indices = np.array([int(f0_data[cg]["band_idx"]) for cg in char_groups], dtype=np.int64)
    # Strict 4-band uniform (25% each) weights for Stage 2 Prior fitting/training
    weights = np.array([float(f0_data[cg]["sampling_weight"]) for cg in char_groups], dtype=np.float64)

    # 1. P2_gmm_t1.0
    p2 = F0BalancedGMMPrior.fit(
        codes,
        band_indices,
        num_bands=len(F0_BANDS),
        components_per_band=gmm_components,
        reg_covar=1e-3,
        seed=seed,
    )
    p2_path = p2.save(priors_dir / "P2_gmm.npz")

    # 2. P3a_flow_smooth020 (exp/002 baseline capacity)
    p3a, meta_p3a = train_flow_prior(
        codes,
        weights,
        prior_name="P3a_flow_smooth020",
        steps=10000,
        batch_size=256,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=0.0,
        smooth_nn_frac=0.20,
        width=384,
        num_blocks=5,
        seed=seed,
        device=device,
    )
    p3a_path = p3a.save(priors_dir / "P3a_flow_smooth020.pt", extra=meta_p3a)

    # 3. P3b_flow_smooth050 (regularized + high smoothing)
    p3b, meta_p3b = train_flow_prior(
        codes,
        weights,
        prior_name="P3b_flow_smooth050",
        steps=8000,
        batch_size=256,
        lr=1e-3,
        weight_decay=1e-3,
        dropout=0.1,
        smooth_nn_frac=0.50,
        width=256,
        num_blocks=3,
        seed=seed + 1,
        device=device,
    )
    p3b_path = p3b.save(priors_dir / "P3b_flow_smooth050.pt", extra=meta_p3b)

    # 4. P3c_knn_mixup_flow (intra-band kNN-Mixup Flow Prior)
    p3c, meta_p3c = train_flow_prior(
        codes,
        weights,
        prior_name="P3c_knn_mixup_flow",
        band_indices=band_indices,
        use_knn_mixup=True,
        knn_k=6,
        beta_alpha=2.0,
        steps=8000,
        batch_size=256,
        lr=1e-3,
        weight_decay=1e-3,
        dropout=0.1,
        smooth_nn_frac=0.15,
        width=256,
        num_blocks=3,
        seed=seed + 2,
        device=device,
    )
    p3c_path = p3c.save(priors_dir / "P3c_knn_mixup_flow.pt", extra=meta_p3c)

    # Latent-space NN diagnostics on 16 fixed eval seeds
    eval_seeds = list(EVAL_SREF_SEEDS)
    latent_nn_eval16 = {
        "P2_gmm_t1.0": compute_nn_stats(
            np.stack([p2.sample_u(s, temperature=1.0) for s in eval_seeds], axis=0), codes
        ),
        "P3a_flow_smooth020_t1.0": compute_nn_stats(
            np.stack([p3a.sample_u(s, temperature=1.0) for s in eval_seeds], axis=0), codes
        ),
        "P3b_flow_smooth050_t1.0": compute_nn_stats(
            np.stack([p3b.sample_u(s, temperature=1.0) for s in eval_seeds], axis=0), codes
        ),
        "P3c_knn_mixup_flow_t0.9": compute_nn_stats(
            np.stack([p3c.sample_u(s, temperature=0.9) for s in eval_seeds], axis=0), codes
        ),
        "P3c_knn_mixup_flow_t1.0": compute_nn_stats(
            np.stack([p3c.sample_u(s, temperature=1.0) for s in eval_seeds], axis=0), codes
        ),
    }

    train_nn_self = compute_train_self_nn_stats(codes)
    summary = {
        "stage1_ckpt": str(stage1_ckpt),
        "num_train_codes": int(codes.shape[0]),
        "latent_dim": int(codes.shape[1]),
        "train_codes_nn_stats": train_nn_self,
        "paths": {
            "P2_gmm": str(p2_path),
            "P3a_flow_smooth020": str(p3a_path),
            "P3b_flow_smooth050": str(p3b_path),
            "P3c_knn_mixup_flow": str(p3c_path),
        },
        "flow_training": {
            "P3a_flow_smooth020": meta_p3a,
            "P3b_flow_smooth050": meta_p3b,
            "P3c_knn_mixup_flow": meta_p3c,
        },
        "latent_nn_eval16": latent_nn_eval16,
    }
    (priors_dir / "priors_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )

    print(f"[stage2] Saved 4 priors to {priors_dir}", flush=True)
    print(f"[stage2] Train codes NN1={train_nn_self['train_nn1_mean']} (NN1/NN2={train_nn_self['train_nn1_over_nn2_mean']})", flush=True)
    for name, meta in summary["flow_training"].items():
        print(
            f"[stage2]   {name}: init={meta['init_loss_mean']} final={meta['final_loss_mean']} "
            f"sigma_smooth={meta['sigma_smooth']} ({meta['elapsed_sec']}s)",
            flush=True,
        )
    print("[stage2] Eval-16 latent NN stats:", flush=True)
    for name, stats in latent_nn_eval16.items():
        print(
            f"[stage2]   {name}: NN1={stats['nn1_dist_mean']} (min={stats['nn1_dist_min']}) "
            f"NN1/NN2={stats['nn1_over_nn2_mean']}",
            flush=True,
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Train 4 F0-balanced priors (exp/003).")
    parser.add_argument("--stage1-ckpt", type=Path, default=STAGE1_CKPT)
    parser.add_argument("--f0-json", type=Path, default=F0_JSON)
    parser.add_argument("--priors-dir", type=Path, default=PRIORS_DIR)
    parser.add_argument("--gmm-components", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_stage2(
        stage1_ckpt=args.stage1_ckpt,
        f0_json=args.f0_json,
        priors_dir=args.priors_dir,
        gmm_components=args.gmm_components,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
