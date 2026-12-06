"""Experiment 003: F0-balanced cohort + bias-free annealed E2E Sparse Inversion vs Dense W/C + NN-OMP."""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from schedulefree import RAdamScheduleFree
from torch import nn
from torch.nn import functional as F

from exp.lib.data import (
    CharacterSampler,
    SpeakerDataset,
    evaluate_bank,
    load_frozen_teacher,
    speaker_losses,
)
from exp.lib.f0_cohort import F0_BANDS, compute_character_f0_map, select_f0_balanced_cohort
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, setup_deterministic
from exp.lib.sparse import (
    CodeTopKSAE,
    DenseWCBank,
    SparseDictionaryBank,
    sparse_encode_nnomp,
)

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "checkpoints"


def annealed_k(round_idx: int, total_rounds: int, k_start: int, k_target: int, frac: float) -> int:
    anneal_rounds = max(1, int(round(total_rounds * frac)))
    if round_idx >= anneal_rounds:
        return k_target
    progress = round_idx / anneal_rounds
    # Cosine decay from k_start to k_target
    val = k_target + 0.5 * (k_start - k_target) * (1.0 + math.cos(math.pi * progress))
    return max(k_target, int(round(val)))


def train_paired_banks(
    phase: str,
    cfg: dict,
    dataset: SpeakerDataset,
    teacher,
    dense: DenseWCBank,
    sparse: SparseDictionaryBank,
) -> dict:
    tr = cfg["training"]
    mcfg = cfg["model"]
    nchar = tr["characters_per_batch"]
    nutt = tr["utterances_per_character"]
    target_updates = tr[f"{phase}_updates"]
    eval_every = tr[f"{phase}_eval_every"]
    assert len(dataset.names) % nchar == 0
    steps_per_round = len(dataset.names) // nchar

    dense_params = [{"params": dense.codes.parameters(), "lr": tr["code_lr"]}]
    sparse_params = [{"params": sparse.logits.parameters(), "lr": tr["sparse_logit_lr"]}]
    if phase == "joint":
        dense_params.append({"params": [dense.basis], "lr": tr["map_lr"]})
        sparse_params.append({"params": [sparse.dictionary, sparse.proj], "lr": tr["sparse_dict_lr"]})

    opt_dense = torch.optim.AdamW(dense_params, weight_decay=tr["weight_decay"])
    opt_sparse = torch.optim.AdamW(sparse_params, weight_decay=tr["weight_decay"])
    sampler = CharacterSampler(dataset.splits["train"], cfg["seed"] + (0 if phase == "joint" else 100))
    rng = torch.Generator(device="cuda").manual_seed(cfg["seed"] + (1 if phase == "joint" else 101))
    loss_cfg = {
        "duration_weight": tr["duration_weight"],
        "duration_huber_delta": tr["duration_huber_delta"],
    }

    best = {
        "dense": {"loss": float("inf"), "round": 0, "state": None},
        "sparse": {"loss": float("inf"), "round": 0, "state": None},
    }
    history = []
    anneal_rounds = max(1, int(round(target_updates * mcfg["k_anneal_fraction"])))

    def run_eval(round_idx: int, step_idx: int) -> dict:
        dense.eval()
        sparse.eval()
        with torch.no_grad():
            d_emb = dense(range(len(dataset.names)))
            # Always evaluate sparse at exact target k!
            s_emb = sparse(range(len(dataset.names)))
            z_all = sparse.sparse_codes(range(len(dataset.names)), ste=False)
        d_m = evaluate_bank(
            teacher,
            dataset,
            d_emb,
            split="validation",
            eval_batch_size=tr["eval_batch_size"],
            eval_timesteps=tuple(tr["eval_timesteps"]),
            duration_weight=tr["duration_weight"],
            duration_huber_delta=tr["duration_huber_delta"],
            seed=cfg["seed"],
        )
        s_m = evaluate_bank(
            teacher,
            dataset,
            s_emb,
            split="validation",
            eval_batch_size=tr["eval_batch_size"],
            eval_timesteps=tuple(tr["eval_timesteps"]),
            duration_weight=tr["duration_weight"],
            duration_huber_delta=tr["duration_huber_delta"],
            seed=cfg["seed"],
        )
        active_feats = int((z_all > 0).any(dim=0).sum().item())
        mean_l0 = float((z_all > 0).sum(dim=1).float().mean().item())
        d_rms = float(d_emb.square().mean().sqrt().item())
        s_rms = float(s_emb.square().mean().sqrt().item())
        rec = {
            "phase": phase,
            "round": round_idx,
            "step": step_idx,
            "dense_val": d_m,
            "sparse_val": s_m,
            "sparse_active_features": active_feats,
            "sparse_mean_l0": round(mean_l0, 2),
            "dense_token_rms": round(d_rms, 4),
            "sparse_token_rms": round(s_rms, 4),
        }
        if round_idx > 0:
            if d_m["loss"] < best["dense"]["loss"]:
                best["dense"] = {
                    "loss": d_m["loss"],
                    "round": round_idx,
                    "state": {k: v.detach().cpu().clone() for k, v in dense.state_dict().items()},
                }
            # Only select sparse checkpoint once annealing has completed (or at final round)
            if (round_idx >= anneal_rounds or round_idx == target_updates) and s_m["loss"] < best["sparse"]["loss"]:
                best["sparse"] = {
                    "loss": s_m["loss"],
                    "round": round_idx,
                    "state": {k: v.detach().cpu().clone() for k, v in sparse.state_dict().items()},
                }
        history.append(rec)
        print(
            f"[{phase} r={round_idx:3d}] dense fm={d_m['fm_mse']:.4f} (rms={d_rms:.3f}) | "
            f"e2e_sparse fm={s_m['fm_mse']:.4f} (rms={s_rms:.3f}, active={active_feats}/{mcfg['features']}, L0={mean_l0:.1f})",
            flush=True,
        )
        dense.train()
        sparse.train()
        return rec

    t0 = time.perf_counter()
    run_eval(0, 0)
    total_steps = steps_per_round * target_updates
    for step in range(1, total_steps + 1):
        round_now = (step - 1) // steps_per_round
        cur_k = annealed_k(round_now, target_updates, mcfg["k_anneal_start"], mcfg["k"], mcfg["k_anneal_fraction"])

        chosen, indices, _ = sampler.next(nchar, nutt, target_updates)
        batch = dataset.batch(indices, teacher)
        shape = batch["x0"].shape
        noise = torch.randn(shape, device="cuda", generator=rng)
        t = torch.randn(shape[0], device="cuda", generator=rng).sigmoid().clamp(0.001, 0.999)

        # 1. Dense W/C step
        opt_dense.zero_grad(set_to_none=True)
        d_tokens = dense(chosen).repeat_interleave(nutt, dim=0)
        d_losses = speaker_losses(teacher, batch, d_tokens.to(teacher.dtype), loss_cfg, noise=noise, t=t)
        d_loss = d_losses["loss"].view(nchar, nutt).mean(1).sum()
        d_loss.backward()
        for j in chosen:
            nn.utils.clip_grad_norm_([dense.codes[j]], tr["gradient_clip"], error_if_nonfinite=True)
        if phase == "joint":
            dense.basis.grad.div_(nchar)
            nn.utils.clip_grad_norm_([dense.basis], tr["gradient_clip"], error_if_nonfinite=True)
        opt_dense.step()

        # 2. End-to-End Sparse Dictionary step with progressive TopK annealing
        opt_sparse.zero_grad(set_to_none=True)
        s_tokens = sparse(chosen, k_override=cur_k).repeat_interleave(nutt, dim=0)
        s_losses = speaker_losses(teacher, batch, s_tokens.to(teacher.dtype), loss_cfg, noise=noise, t=t)
        s_loss = s_losses["loss"].view(nchar, nutt).mean(1).sum()
        s_loss.backward()
        for j in chosen:
            nn.utils.clip_grad_norm_([sparse.logits[j]], tr["gradient_clip"], error_if_nonfinite=True)
        if phase == "joint":
            for p in (sparse.dictionary, sparse.proj):
                p.grad.div_(nchar)
            nn.utils.clip_grad_norm_(
                [sparse.dictionary, sparse.proj], tr["gradient_clip"], error_if_nonfinite=True
            )
        opt_sparse.step()

        for j in chosen:
            sampler.updates[j] += 1

        if step % (steps_per_round * eval_every) == 0 or step == total_steps:
            run_eval(step // steps_per_round, step)

    elapsed = time.perf_counter() - t0
    dense.load_state_dict(best["dense"]["state"])
    sparse.load_state_dict(best["sparse"]["state"])
    dense.eval()
    sparse.eval()
    return {
        "phase": phase,
        "elapsed_seconds": round(elapsed, 2),
        "best_dense_round": best["dense"]["round"],
        "best_sparse_round": best["sparse"]["round"],
        "history": history,
    }


def fit_posthoc_sae(
    train_codes: torch.Tensor,
    val_codes: torch.Tensor,
    cfg: dict,
) -> tuple[CodeTopKSAE, dict]:
    mcfg = cfg["model"]
    scfg = cfg["posthoc_sae"]
    device = train_codes.device
    sae = CodeTopKSAE(dim=mcfg["code_dim"], features=mcfg["features"], k=mcfg["k"], seed=cfg["seed"] + 10).to(device)
    train_mean = train_codes.mean(dim=0)
    sae.bias.requires_grad_(False).copy_(train_mean)

    opt = RAdamScheduleFree(
        [p for p in sae.parameters() if p.requires_grad], lr=scfg["lr"], weight_decay=0.0, foreach=False
    )
    rng = torch.Generator(device=device).manual_seed(cfg["seed"] + 20)
    best_val, best_step, best_state = float("inf"), 0, None

    opt.train()
    sae.train()
    for step in range(1, scfg["steps"] + 1):
        idx = torch.randint(len(train_codes), (scfg["batch_size"],), generator=rng, device=device)
        batch = train_codes[idx]
        opt.zero_grad(set_to_none=True)
        recon, _ = sae(batch)
        loss = F.mse_loss(recon, batch)
        loss.backward()
        opt.step()

        if step % scfg["eval_every"] == 0 or step == scfg["steps"]:
            opt.eval()
            sae.eval()
            with torch.no_grad():
                v_recon, _ = sae(val_codes)
                v_loss = F.mse_loss(v_recon, val_codes).item()
            if v_loss < best_val:
                best_val, best_step = v_loss, step
                best_state = {k: v.detach().cpu().clone() for k, v in sae.state_dict().items()}
            sae.train()
            opt.train()

    sae.load_state_dict(best_state)
    sae.eval()
    return sae, {"best_step": best_step, "best_val_loss": best_val}


@torch.no_grad()
def code_and_token_metrics(
    target_codes: torch.Tensor, recon_codes: torch.Tensor, dense_bank: DenseWCBank, train_mean: torch.Tensor
) -> dict[str, float]:
    c_r2 = float(1.0 - (recon_codes - target_codes).square().sum() / (target_codes - train_mean[None]).square().sum())
    t_target = dense_bank.decode_codes(target_codes)
    t_recon = dense_bank.decode_codes(recon_codes)
    t_mean = dense_bank.decode_codes(train_mean[None])
    t_r2 = float(1.0 - (t_recon - t_target).square().sum() / (t_target - t_mean).square().sum())
    cos = float(F.cosine_similarity(t_recon.flatten(1), t_target.flatten(1), dim=1).mean().item())
    return {"code_r2": round(c_r2, 4), "token_r2": round(t_r2, 4), "token_cosine": round(cos, 4)}


def main() -> None:
    cfg = read_json(ROOT / "config.json")
    setup_deterministic(cfg["seed"])
    CKPT.mkdir(parents=True, exist_ok=True)

    f0_cache = ROOT / "artifacts/f0_catalog.json"
    if f0_cache.exists():
        f0_map = read_json(f0_cache)
    else:
        print("Computing F0 catalog across dataset_v1 train/validation characters...", flush=True)
        t_f0 = time.perf_counter()
        f0_map = compute_character_f0_map(sae_splits=("train", "validation"), clips_per_char=2, max_workers=8)
        atomic_json(f0_cache, f0_map)
        print(f"Computed F0 for {len(f0_map)} characters in {time.perf_counter() - t_f0:.1f}s", flush=True)

    ccfg = cfg["cohort"]
    joint_names = select_f0_balanced_cohort(
        f0_map, sae_split="train", per_band=ccfg["joint_per_band"], salt=ccfg["salt"]
    )
    transfer_names = select_f0_balanced_cohort(
        f0_map,
        sae_split="validation",
        per_band=ccfg["transfer_per_band"],
        salt=ccfg["salt"],
        must_include=tuple(ccfg["must_include_transfer"]),
    )
    assert set(joint_names).isdisjoint(transfer_names)

    cohort_info = {
        "bands": [name for name, _, _ in F0_BANDS],
        "joint": [{"character": c, **f0_map[c]} for c in joint_names],
        "transfer": [{"character": c, **f0_map[c]} for c in transfer_names],
    }
    atomic_json(ROOT / "cohorts.json", cohort_info)
    print(f"Selected {len(joint_names)} F0-balanced joint chars and {len(transfer_names)} unseen transfer chars.", flush=True)

    joint_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, joint_names, cache_mib=cfg["training"]["tensor_cache_mib"])
    transfer_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, transfer_names, cache_mib=cfg["training"]["tensor_cache_mib"])
    teacher, _ = load_frozen_teacher(joint_ds, precision=cfg["training"]["precision"], device="cuda")

    mcfg = cfg["model"]
    dense_joint = DenseWCBank(
        len(joint_names),
        tokens=mcfg["tokens"],
        code_dim=mcfg["code_dim"],
        speaker_dim=mcfg["speaker_dim"],
        init_std=mcfg["init_std"],
        use_bias=mcfg["use_bias"],
        seed=cfg["seed"],
    ).cuda()
    sparse_joint = SparseDictionaryBank(
        len(joint_names),
        tokens=mcfg["tokens"],
        features=mcfg["features"],
        k=mcfg["k"],
        speaker_dim=mcfg["speaker_dim"],
        bottleneck_dim=mcfg["code_dim"],
        init_mode="zero",
        use_bias=mcfg["use_bias"],
        ste_negative_slope=1.0,
        seed=cfg["seed"],
    ).cuda()

    joint_log = train_paired_banks("joint", cfg, joint_ds, teacher, dense_joint, sparse_joint)
    save_file(
        {"C": dense_joint.code_matrix().detach().cpu(), "W": dense_joint.basis.detach().cpu()},
        str(CKPT / "joint_dense.safetensors"),
    )
    save_file(
        {
            "logits": torch.stack(list(sparse_joint.logits)).detach().cpu(),
            "z": sparse_joint.sparse_codes(ste=False).detach().cpu(),
            "dictionary": sparse_joint.dictionary.detach().cpu(),
            "proj": sparse_joint.proj.detach().cpu(),
        },
        str(CKPT / "joint_sparse.safetensors"),
    )

    dense_transfer = DenseWCBank(
        len(transfer_names),
        tokens=mcfg["tokens"],
        code_dim=mcfg["code_dim"],
        speaker_dim=mcfg["speaker_dim"],
        init_std=mcfg["init_std"],
        use_bias=mcfg["use_bias"],
        seed=cfg["seed"] + 50,
        frozen_basis=dense_joint.basis.detach(),
    ).cuda()
    sparse_transfer = SparseDictionaryBank(
        len(transfer_names),
        tokens=mcfg["tokens"],
        features=mcfg["features"],
        k=mcfg["k"],
        speaker_dim=mcfg["speaker_dim"],
        bottleneck_dim=mcfg["code_dim"],
        init_mode="zero",
        use_bias=mcfg["use_bias"],
        ste_negative_slope=1.0,
        seed=cfg["seed"] + 50,
        frozen_dict=sparse_joint.dictionary.detach(),
        frozen_proj=sparse_joint.proj.detach(),
    ).cuda()

    transfer_log = train_paired_banks("transfer", cfg, transfer_ds, teacher, dense_transfer, sparse_transfer)
    save_file(
        {"C": dense_transfer.code_matrix().detach().cpu(), "W": dense_transfer.basis.detach().cpu()},
        str(CKPT / "transfer_dense.safetensors"),
    )
    save_file(
        {
            "logits": torch.stack(list(sparse_transfer.logits)).detach().cpu(),
            "z": sparse_transfer.sparse_codes(ste=False).detach().cpu(),
            "dictionary": sparse_transfer.dictionary.detach().cpu(),
            "proj": sparse_transfer.proj.detach().cpu(),
        },
        str(CKPT / "transfer_sparse.safetensors"),
    )

    # Post-hoc CodeTopKSAE on Dense W/C (1-layer encoder vs W-weighted NN-OMP)
    c_train = dense_joint.code_matrix().detach()
    c_val = dense_transfer.code_matrix().detach()
    train_mean = c_train.mean(dim=0)
    sae, sae_info = fit_posthoc_sae(c_train, c_val, cfg)

    W_flat = dense_joint.basis.detach().permute(1, 0, 2).reshape(mcfg["code_dim"], -1).double()
    eigvals, eigvecs = torch.linalg.eigh((W_flat @ W_flat.T).float())
    M_token = (eigvals.clamp_min(0.0).sqrt()[:, None] * eigvecs.T).cuda()

    with torch.no_grad():
        c_hat_enc = sae.decode(sae.encode(c_val))
        z_nnomp = sparse_encode_nnomp(c_val, sae.decoder_rows(), sae.bias, k=mcfg["k"], metric_matrix=M_token)
        c_hat_nnomp = sae.decode(z_nnomp)
        conditions_tokens = {
            "train_mean_k0": dense_transfer.decode_codes(train_mean[None].expand_as(c_val)),
            "dense_wc_128d": dense_transfer.decode_codes(c_val),
            "posthoc_sae_encoder_k32": dense_transfer.decode_codes(c_hat_enc),
            "posthoc_sae_nnomp_token_k32": dense_transfer.decode_codes(c_hat_nnomp),
            "e2e_sparse_k32": sparse_transfer(range(len(transfer_names))),
        }

    save_file(
        {k: v.detach().cpu().contiguous() for k, v in conditions_tokens.items()},
        str(CKPT / "transfer_condition_tokens.safetensors"),
    )

    tr = cfg["training"]
    test_eval = {}
    for name, tokens in conditions_tokens.items():
        test_eval[name] = evaluate_bank(
            teacher,
            transfer_ds,
            tokens,
            split="test",
            eval_batch_size=tr["eval_batch_size"],
            eval_timesteps=tuple(tr["eval_timesteps"]),
            duration_weight=tr["duration_weight"],
            duration_huber_delta=tr["duration_huber_delta"],
            seed=cfg["seed"] + 999,
        )
        print(
            f"[TEST transfer 16 chars] {name:30s}: fm_mse={test_eval[name]['fm_mse']:.4f}, "
            f"loss={test_eval[name]['loss']:.4f}, dur_mae={test_eval[name]['duration_frames_mae']:.2f}",
            flush=True,
        )

    with torch.no_grad():
        z_j = sparse_joint.sparse_codes(ste=False)
        z_t = sparse_transfer.sparse_codes(ste=False)
        e2e_stats = {
            "joint_active_features": int((z_j > 0).any(dim=0).sum().item()),
            "joint_mean_l0": round(float((z_j > 0).sum(dim=1).float().mean().item()), 2),
            "transfer_active_features": int((z_t > 0).any(dim=0).sum().item()),
            "transfer_mean_l0": round(float((z_t > 0).sum(dim=1).float().mean().item()), 2),
            "transfer_overlap_with_joint": int(((z_j > 0).any(dim=0) & (z_t > 0).any(dim=0)).sum().item()),
        }

    results = {
        "config": cfg,
        "joint_training": joint_log,
        "transfer_training": transfer_log,
        "posthoc_sae_fit": sae_info,
        "representation_metrics_transfer": {
            "posthoc_sae_encoder_k32": code_and_token_metrics(c_val, c_hat_enc, dense_transfer, train_mean),
            "posthoc_sae_nnomp_token_k32": code_and_token_metrics(c_val, c_hat_nnomp, dense_transfer, train_mean),
        },
        "e2e_sparse_stats": e2e_stats,
        "heldout_test_metrics_transfer": test_eval,
    }
    atomic_json(ROOT / "results.json", results)
    print("\nSaved results to", ROOT / "results.json", flush=True)


if __name__ == "__main__":
    main()
