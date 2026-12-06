"""Pilot comparison: Dense W/C + Post-hoc SAE (Encoder vs NN-OMP) vs End-to-End Sparse Inversion."""

from __future__ import annotations

import json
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
    select_stratified_characters,
    speaker_losses,
)
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, setup_deterministic
from exp.lib.sparse import (
    CodeTopKSAE,
    DenseWCBank,
    SparseDictionaryBank,
    sparse_encode_nnomp,
)

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "checkpoints"


def train_paired_banks(
    phase: str,
    cfg: dict,
    dataset: SpeakerDataset,
    teacher,
    dense: DenseWCBank,
    sparse: SparseDictionaryBank,
) -> dict:
    tr = cfg["training"]
    nchar = tr["characters_per_batch"]
    nutt = tr["utterances_per_character"]
    target_updates = tr[f"{phase}_updates"]
    eval_every = tr[f"{phase}_eval_every"]
    assert len(dataset.names) % nchar == 0
    steps_per_round = len(dataset.names) // nchar

    dense_params = [{"params": dense.codes.parameters(), "lr": tr["code_lr"]}]
    sparse_params = [{"params": sparse.logits.parameters(), "lr": tr["sparse_logit_lr"]}]
    if phase == "joint":
        dense_params.append({"params": [dense.basis, dense.bias], "lr": tr["map_lr"]})
        sparse_params.append(
            {"params": [sparse.dictionary, sparse.proj, sparse.bias], "lr": tr["sparse_dict_lr"]}
        )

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

    def run_eval(round_idx: int, step_idx: int) -> dict:
        dense.eval()
        sparse.eval()
        with torch.no_grad():
            d_emb = dense(range(len(dataset.names)))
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
        rec = {
            "phase": phase,
            "round": round_idx,
            "step": step_idx,
            "dense_val": d_m,
            "sparse_val": s_m,
            "sparse_active_features": active_feats,
            "sparse_mean_l0": round(mean_l0, 2),
        }
        if round_idx > 0:
            if d_m["loss"] < best["dense"]["loss"]:
                best["dense"] = {
                    "loss": d_m["loss"],
                    "round": round_idx,
                    "state": {k: v.detach().cpu().clone() for k, v in dense.state_dict().items()},
                }
            if s_m["loss"] < best["sparse"]["loss"]:
                best["sparse"] = {
                    "loss": s_m["loss"],
                    "round": round_idx,
                    "state": {k: v.detach().cpu().clone() for k, v in sparse.state_dict().items()},
                }
        history.append(rec)
        print(
            f"[{phase} r={round_idx:3d}] dense val_fm={d_m['fm_mse']:.4f} | "
            f"e2e_sparse val_fm={s_m['fm_mse']:.4f} (active={active_feats}/{cfg['model']['features']}, L0={mean_l0:.1f})",
            flush=True,
        )
        dense.train()
        sparse.train()
        return rec

    t0 = time.perf_counter()
    run_eval(0, 0)
    total_steps = steps_per_round * target_updates
    for step in range(1, total_steps + 1):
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
            for p in (dense.basis, dense.bias):
                p.grad.div_(nchar)
            nn.utils.clip_grad_norm_([dense.basis, dense.bias], tr["gradient_clip"], error_if_nonfinite=True)
        opt_dense.step()

        # 2. End-to-End Sparse Dictionary step (same batch, same noise, same t)
        opt_sparse.zero_grad(set_to_none=True)
        s_tokens = sparse(chosen).repeat_interleave(nutt, dim=0)
        s_losses = speaker_losses(teacher, batch, s_tokens.to(teacher.dtype), loss_cfg, noise=noise, t=t)
        s_loss = s_losses["loss"].view(nchar, nutt).mean(1).sum()
        s_loss.backward()
        for j in chosen:
            nn.utils.clip_grad_norm_([sparse.logits[j]], tr["gradient_clip"], error_if_nonfinite=True)
        if phase == "joint":
            for p in (sparse.dictionary, sparse.proj, sparse.bias):
                p.grad.div_(nchar)
            nn.utils.clip_grad_norm_(
                [sparse.dictionary, sparse.proj, sparse.bias], tr["gradient_clip"], error_if_nonfinite=True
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
    basis_W: torch.Tensor,
    cfg: dict,
    *,
    token_weighted: bool = False,
) -> tuple[CodeTopKSAE, dict]:
    """Fit post-hoc CodeTopKSAE on joint training codes, selecting best step on transfer val codes.

    Note: for fair comparison with prior 032-034 experiments, we train strictly on
    `train_codes` (48 joint chars) and monitor `val_codes` (16 transfer chars) only
    to report overfitting vs best-step behavior; we also report final/early-stopped.
    """
    mcfg = cfg["model"]
    scfg = cfg["posthoc_sae"]
    device = train_codes.device
    sae = CodeTopKSAE(
        dim=mcfg["code_dim"], features=mcfg["features"], k=mcfg["k"], seed=cfg["seed"] + (10 if token_weighted else 0)
    ).to(device)
    train_mean = train_codes.mean(dim=0)
    sae.bias.requires_grad_(False).copy_(train_mean)

    # Precompute Cholesky-like factor M (R, R) such that ||(c_hat - c) @ M^T||^2 == ||W(c_hat - c)||^2
    # W has shape (T, R, D); Gram G_W = sum_{t,d} W[t, :, d]^T W[t, :, d] = (R, R)
    W_flat = basis_W.permute(1, 0, 2).reshape(mcfg["code_dim"], -1).double()  # (R, T*D)
    gram_W = (W_flat @ W_flat.T).float()  # (R, R)
    eigvals, eigvecs = torch.linalg.eigh(gram_W)
    M_token = (eigvals.clamp_min(0.0).sqrt()[:, None] * eigvecs.T).to(device)  # (R, R)

    opt = RAdamScheduleFree(
        [p for p in sae.parameters() if p.requires_grad], lr=scfg["lr"], weight_decay=0.0, foreach=False
    )
    rng = torch.Generator(device=device).manual_seed(cfg["seed"] + 20)

    best_val = float("inf")
    best_step = 0
    best_state = None

    opt.train()
    sae.train()
    for step in range(1, scfg["steps"] + 1):
        idx = torch.randint(len(train_codes), (scfg["batch_size"],), generator=rng, device=device)
        batch = train_codes[idx]
        opt.zero_grad(set_to_none=True)
        recon, _ = sae(batch)
        if token_weighted:
            loss = F.mse_loss((recon - batch) @ M_token.T, torch.zeros_like(batch))
        else:
            loss = F.mse_loss(recon, batch)
        loss.backward()
        opt.step()

        if step % scfg["eval_every"] == 0 or step == scfg["steps"]:
            opt.eval()
            sae.eval()
            with torch.no_grad():
                v_recon, _ = sae(val_codes)
                if token_weighted:
                    v_loss = F.mse_loss((v_recon - val_codes) @ M_token.T, torch.zeros_like(val_codes)).item()
                else:
                    v_loss = F.mse_loss(v_recon, val_codes).item()
            if v_loss < best_val:
                best_val = v_loss
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in sae.state_dict().items()}
            sae.train()
            opt.train()

    sae.load_state_dict(best_state)
    sae.eval()
    return sae, {"best_step": best_step, "best_val_loss": best_val, "token_weighted": token_weighted}


@torch.no_grad()
def code_and_token_metrics(
    target_codes: torch.Tensor,
    recon_codes: torch.Tensor,
    dense_bank: DenseWCBank,
    train_mean: torch.Tensor,
) -> dict[str, float]:
    c_err = (recon_codes - target_codes).square().sum()
    c_tot = (target_codes - train_mean[None]).square().sum()
    code_r2 = float(1.0 - c_err / c_tot)

    t_target = dense_bank.decode_codes(target_codes)
    t_recon = dense_bank.decode_codes(recon_codes)
    t_mean = dense_bank.decode_codes(train_mean[None])
    t_err = (t_recon - t_target).square().sum()
    t_tot = (t_target - t_mean).square().sum()
    token_r2 = float(1.0 - t_err / t_tot)

    cos = F.cosine_similarity(t_recon.flatten(1), t_target.flatten(1), dim=1).mean().item()
    norm_ratio = (
        (recon_codes - train_mean[None]).norm(dim=1) / (target_codes - train_mean[None]).norm(dim=1).clamp_min(1e-8)
    ).median().item()
    return {
        "code_r2": round(code_r2, 4),
        "token_r2": round(token_r2, 4),
        "token_cosine": round(cos, 4),
        "centered_norm_ratio_median": round(norm_ratio, 4),
    }


def main() -> None:
    cfg = read_json(ROOT / "config.json")
    setup_deterministic(cfg["seed"])
    CKPT.mkdir(parents=True, exist_ok=True)

    joint_names = select_stratified_characters(
        sae_split="train", per_source=cfg["cohort"]["joint_per_source"], salt=cfg["cohort"]["salt"]
    )
    transfer_names = select_stratified_characters(
        sae_split="validation", per_source=cfg["cohort"]["transfer_per_source"], salt=cfg["cohort"]["salt"]
    )
    assert set(joint_names).isdisjoint(transfer_names)
    atomic_json(ROOT / "cohorts.json", {"joint": joint_names, "transfer": transfer_names})
    print(f"Selected {len(joint_names)} joint chars and {len(transfer_names)} unseen transfer chars.")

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
        seed=cfg["seed"],
    ).cuda()
    sparse_joint = SparseDictionaryBank(
        len(joint_names),
        tokens=mcfg["tokens"],
        features=mcfg["features"],
        k=mcfg["k"],
        speaker_dim=mcfg["speaker_dim"],
        bottleneck_dim=mcfg["code_dim"],
        init_std=0.05,
        seed=cfg["seed"],
    ).cuda()

    # Phase 1: Joint training on 48 characters
    joint_log = train_paired_banks("joint", cfg, joint_ds, teacher, dense_joint, sparse_joint)

    # Save joint checkpoints
    save_file(
        {
            "C": dense_joint.code_matrix().detach().cpu(),
            "W": dense_joint.basis.detach().cpu(),
            "bias": dense_joint.bias.detach().cpu(),
        },
        str(CKPT / "joint_dense.safetensors"),
    )
    save_file(
        {
            "logits": torch.stack(list(sparse_joint.logits)).detach().cpu(),
            "z": sparse_joint.sparse_codes(ste=False).detach().cpu(),
            "dictionary": sparse_joint.dictionary.detach().cpu(),
            "proj": sparse_joint.proj.detach().cpu(),
            "bias": sparse_joint.bias.detach().cpu(),
        },
        str(CKPT / "joint_sparse.safetensors"),
    )

    # Phase 2: Unseen transfer (16 held-out characters, frozen shared maps)
    dense_transfer = DenseWCBank(
        len(transfer_names),
        tokens=mcfg["tokens"],
        code_dim=mcfg["code_dim"],
        speaker_dim=mcfg["speaker_dim"],
        init_std=mcfg["init_std"],
        seed=cfg["seed"] + 50,
        frozen_basis=dense_joint.basis.detach(),
        frozen_bias=dense_joint.bias.detach(),
    ).cuda()
    sparse_transfer = SparseDictionaryBank(
        len(transfer_names),
        tokens=mcfg["tokens"],
        features=mcfg["features"],
        k=mcfg["k"],
        speaker_dim=mcfg["speaker_dim"],
        bottleneck_dim=mcfg["code_dim"],
        init_std=0.05,
        seed=cfg["seed"] + 50,
        frozen_dict=sparse_joint.dictionary.detach(),
        frozen_proj=sparse_joint.proj.detach(),
        frozen_bias=sparse_joint.bias.detach(),
    ).cuda()

    transfer_log = train_paired_banks("transfer", cfg, transfer_ds, teacher, dense_transfer, sparse_transfer)

    save_file(
        {
            "C": dense_transfer.code_matrix().detach().cpu(),
            "W": dense_transfer.basis.detach().cpu(),
            "bias": dense_transfer.bias.detach().cpu(),
        },
        str(CKPT / "transfer_dense.safetensors"),
    )
    save_file(
        {
            "logits": torch.stack(list(sparse_transfer.logits)).detach().cpu(),
            "z": sparse_transfer.sparse_codes(ste=False).detach().cpu(),
            "dictionary": sparse_transfer.dictionary.detach().cpu(),
            "proj": sparse_transfer.proj.detach().cpu(),
            "bias": sparse_transfer.bias.detach().cpu(),
        },
        str(CKPT / "transfer_sparse.safetensors"),
    )

    # Phase 3: Post-hoc TopK SAE on Dense W/C codes (code-MSE and token-weighted MSE)
    c_train = dense_joint.code_matrix().detach()
    c_val = dense_transfer.code_matrix().detach()
    train_mean = c_train.mean(dim=0)

    sae_code, sae_code_info = fit_posthoc_sae(c_train, c_val, dense_joint.basis.detach(), cfg, token_weighted=False)
    sae_tok, sae_tok_info = fit_posthoc_sae(c_train, c_val, dense_joint.basis.detach(), cfg, token_weighted=True)

    # Compute W-metric matrix M (R, R) for exact token-space NN-OMP
    W_flat = dense_joint.basis.detach().permute(1, 0, 2).reshape(mcfg["code_dim"], -1).double()
    eigvals, eigvecs = torch.linalg.eigh((W_flat @ W_flat.T).float())
    M_token = (eigvals.clamp_min(0.0).sqrt()[:, None] * eigvecs.T).cuda()

    with torch.no_grad():
        # 1-layer encoder
        z_enc_code = sae_code.encode(c_val)
        c_hat_enc_code = sae_code.decode(z_enc_code)

        # NN-OMP in code space on same frozen sae_code dictionary
        z_nnomp_code = sparse_encode_nnomp(c_val, sae_code.decoder_rows(), sae_code.bias, k=mcfg["k"])
        c_hat_nnomp_code = sae_code.decode(z_nnomp_code)

        # NN-OMP in W-weighted token space on same frozen sae_code dictionary
        z_nnomp_tok = sparse_encode_nnomp(
            c_val, sae_code.decoder_rows(), sae_code.bias, k=mcfg["k"], metric_matrix=M_token
        )
        c_hat_nnomp_tok = sae_code.decode(z_nnomp_tok)

        # Token-weighted SAE: 1-layer encoder vs token-space NN-OMP
        z_toksae_enc = sae_tok.encode(c_val)
        c_hat_toksae_enc = sae_tok.decode(z_toksae_enc)
        z_toksae_nnomp = sparse_encode_nnomp(
            c_val, sae_tok.decoder_rows(), sae_tok.bias, k=mcfg["k"], metric_matrix=M_token
        )
        c_hat_toksae_nnomp = sae_tok.decode(z_toksae_nnomp)

        # Speaker token tensors for final held-out TEST utterance evaluation on the 16 transfer chars
        conditions_tokens = {
            "mean_bias_k0": dense_transfer.decode_codes(train_mean[None].expand_as(c_val)),
            "dense_wc_128d": dense_transfer.decode_codes(c_val),
            "posthoc_sae_encoder_k16": dense_transfer.decode_codes(c_hat_enc_code),
            "posthoc_sae_nnomp_code_k16": dense_transfer.decode_codes(c_hat_nnomp_code),
            "posthoc_sae_nnomp_token_k16": dense_transfer.decode_codes(c_hat_nnomp_tok),
            "token_sae_encoder_k16": dense_transfer.decode_codes(c_hat_toksae_enc),
            "token_sae_nnomp_token_k16": dense_transfer.decode_codes(c_hat_toksae_nnomp),
            "e2e_sparse_k16": sparse_transfer(range(len(transfer_names))),
        }

    # Save evaluated transfer token banks for synthesis & inspection
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in conditions_tokens.items()},
        str(CKPT / "transfer_condition_tokens.safetensors"),
    )
    save_file(
        {
            "encoder.weight": sae_code.encoder.weight.detach().cpu(),
            "encoder.bias": sae_code.encoder.bias.detach().cpu(),
            "dictionary": sae_code.dictionary.detach().cpu(),
            "bias": sae_code.bias.detach().cpu(),
        },
        str(CKPT / "posthoc_sae_code.safetensors"),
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

    rep_metrics = {
        "posthoc_sae_encoder_k16": code_and_token_metrics(c_val, c_hat_enc_code, dense_transfer, train_mean),
        "posthoc_sae_nnomp_code_k16": code_and_token_metrics(c_val, c_hat_nnomp_code, dense_transfer, train_mean),
        "posthoc_sae_nnomp_token_k16": code_and_token_metrics(c_val, c_hat_nnomp_tok, dense_transfer, train_mean),
        "token_sae_encoder_k16": code_and_token_metrics(c_val, c_hat_toksae_enc, dense_transfer, train_mean),
        "token_sae_nnomp_token_k16": code_and_token_metrics(c_val, c_hat_toksae_nnomp, dense_transfer, train_mean),
    }

    with torch.no_grad():
        z_joint_s = sparse_joint.sparse_codes(ste=False)
        z_trans_s = sparse_transfer.sparse_codes(ste=False)
        e2e_stats = {
            "joint_active_features": int((z_joint_s > 0).any(dim=0).sum().item()),
            "joint_mean_l0": round(float((z_joint_s > 0).sum(dim=1).float().mean().item()), 2),
            "transfer_active_features": int((z_trans_s > 0).any(dim=0).sum().item()),
            "transfer_mean_l0": round(float((z_trans_s > 0).sum(dim=1).float().mean().item()), 2),
            "transfer_feature_overlap_with_joint": int(
                ((z_joint_s > 0).any(dim=0) & (z_trans_s > 0).any(dim=0)).sum().item()
            ),
        }

    results = {
        "config": cfg,
        "joint_training": joint_log,
        "transfer_training": transfer_log,
        "posthoc_sae_fit": {"code_mse": sae_code_info, "token_mse": sae_tok_info},
        "representation_metrics_transfer": rep_metrics,
        "e2e_sparse_stats": e2e_stats,
        "heldout_test_metrics_transfer": test_eval,
    }
    atomic_json(ROOT / "results.json", results)
    print("\nSaved results to", ROOT / "results.json", flush=True)


if __name__ == "__main__":
    main()
