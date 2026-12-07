#!/usr/bin/env python3
"""Stage 2: Fit and train the 3 F0-balanced Priors (Sphere, GMM, Rectified Flow) on 64-d codes."""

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
    F0BalancedSpherePrior,
    FlowVelocityMLP,
)

OUT_DIR = OUTPUTS_ROOT / "002_aligned_bottleneck_and_flow_prior"
STAGE1_CKPT = OUT_DIR / "stage1" / "decoder_and_codes.pt"
F0_JSON = OUT_DIR / "train_char_f0.json"
PRIORS_DIR = OUT_DIR / "priors"


def compute_nn_stats(samples: np.ndarray, ref_codes: np.ndarray) -> dict[str, float]:
    """Compute nearest-neighbor and 2nd-NN distances from samples to training codes."""
    diff = samples[:, None, :] - ref_codes[None, :, :]  # (M, N, D)
    dists = np.linalg.norm(diff, axis=-1)  # (M, N)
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


def train_flow_prior(
    codes: np.ndarray,
    weights: np.ndarray,
    *,
    steps: int = 10000,
    batch_size: int = 256,
    lr: float = 1e-3,
    smooth_nn_frac: float = 0.20,
    width: int = 384,
    num_blocks: int = 5,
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

    # Compute empirical nearest-neighbor distance in standardized 64-d space
    z_t = torch.from_numpy(z_data).to(device)
    dists = torch.cdist(z_t, z_t)
    dists.fill_diagonal_(1e9)
    nn_dist_mean = float(dists.min(dim=1).values.mean().item())
    # In D=64, E[||sigma * eps||_2] = sigma * sqrt(D), so set per-coord sigma_smooth
    dim = codes.shape[1]
    sigma_smooth = float(smooth_nn_frac * nn_dist_mean / math.sqrt(float(dim)))

    net = FlowVelocityMLP(dim=dim, width=width, num_blocks=num_blocks, t_dim=128).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-5)

    probs = torch.from_numpy(w.astype(np.float32)).to(device)
    losses: list[float] = []
    net.train()
    for step in range(1, steps + 1):
        idx = torch.multinomial(probs, batch_size, replacement=True)
        x1 = z_t[idx]
        if sigma_smooth > 0.0:
            x1 = x1 + sigma_smooth * torch.randn_like(x1)
        x0 = torch.randn_like(x1)

        # Stratified uniform t in [0, 1]
        t = (torch.arange(batch_size, device=device, dtype=torch.float32) + torch.rand(batch_size, device=device)) / float(batch_size)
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
    )
    meta = {
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "nn_dist_mean_stdspace": round(nn_dist_mean, 4),
        "smooth_nn_frac": smooth_nn_frac,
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
    flow_steps: int = 6000,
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
    weights = np.array([float(f0_data[cg]["sampling_weight"]) for cg in char_groups], dtype=np.float64)

    # P1: F0-balanced Sphere
    p1 = F0BalancedSpherePrior.fit(codes, weights)
    p1_path = p1.save(priors_dir / "P1_f0_balanced_sphere.npz")

    # P2: F0-balanced GMM
    p2 = F0BalancedGMMPrior.fit(
        codes,
        band_indices,
        num_bands=len(F0_BANDS),
        components_per_band=gmm_components,
        reg_covar=1e-3,
        seed=seed,
    )
    p2_path = p2.save(priors_dir / "P2_f0_balanced_gmm.npz")

    # P3: F0-balanced Flow Matching
    p3, flow_meta = train_flow_prior(
        codes,
        weights,
        steps=flow_steps,
        batch_size=256,
        lr=1e-3,
        smooth_nn_frac=0.20,
        width=384,
        num_blocks=5,
        seed=seed,
        device=device,
    )
    p3_path = p3.save(priors_dir / "P3_f0_balanced_flow.pt", extra=flow_meta)

    # Latent-space NN stats for the 16 eval seeds
    eval_seeds = list(EVAL_SREF_SEEDS)
    p1_u = np.stack([p1.sample_u(s, strength=1.0) for s in eval_seeds], axis=0)
    p2_t085_u = np.stack([p2.sample_u(s, temperature=0.85) for s in eval_seeds], axis=0)
    p2_t100_u = np.stack([p2.sample_u(s, temperature=1.0) for s in eval_seeds], axis=0)
    p3_t090_u = np.stack([p3.sample_u(s, temperature=0.9) for s in eval_seeds], axis=0)
    p3_t100_u = np.stack([p3.sample_u(s, temperature=1.0) for s in eval_seeds], axis=0)

    train_nn = compute_nn_stats(codes, codes)
    # Exclude self-distance (0) for train-to-train NN1
    diff_tr = codes[:, None, :] - codes[None, :, :]
    d_tr = np.linalg.norm(diff_tr, axis=-1)
    np.fill_diagonal(d_tr, 1e9)
    train_nn_self = {
        "train_nn1_mean": round(float(d_tr.min(axis=1).mean()), 4),
        "train_nn1_min": round(float(d_tr.min(axis=1).min()), 4),
        "train_nn1_max": round(float(d_tr.min(axis=1).max()), 4),
    }

    summary = {
        "stage1_ckpt": str(stage1_ckpt),
        "num_train_codes": int(codes.shape[0]),
        "latent_dim": int(codes.shape[1]),
        "train_codes_nn_stats": train_nn_self,
        "p1_path": str(p1_path),
        "p2_path": str(p2_path),
        "p3_path": str(p3_path),
        "flow_training": flow_meta,
        "latent_nn_eval16": {
            "P1_f0_balanced_sphere": compute_nn_stats(p1_u, codes),
            "P2_f0_balanced_gmm_t0.85": compute_nn_stats(p2_t085_u, codes),
            "P2_f0_balanced_gmm_t1.0": compute_nn_stats(p2_t100_u, codes),
            "P3_f0_balanced_flow_t0.9": compute_nn_stats(p3_t090_u, codes),
            "P3_f0_balanced_flow_t1.0": compute_nn_stats(p3_t100_u, codes),
        },
    }
    (priors_dir / "priors_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(f"[stage2] Saved priors to {priors_dir}", flush=True)
    print(f"[stage2] Flow training: {flow_meta}", flush=True)
    print(f"[stage2] Train NN1 mean={train_nn_self['train_nn1_mean']}", flush=True)
    for k, v in summary["latent_nn_eval16"].items():
        print(f"[stage2]   {k}: {v}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Fit and train F0-balanced Priors.")
    parser.add_argument("--stage1-ckpt", type=Path, default=STAGE1_CKPT)
    parser.add_argument("--f0-json", type=Path, default=F0_JSON)
    parser.add_argument("--priors-dir", type=Path, default=PRIORS_DIR)
    parser.add_argument("--flow-steps", type=int, default=10000)
    parser.add_argument("--gmm-components", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_stage2(
        stage1_ckpt=args.stage1_ckpt,
        f0_json=args.f0_json,
        priors_dir=args.priors_dir,
        flow_steps=args.flow_steps,
        gmm_components=args.gmm_components,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
