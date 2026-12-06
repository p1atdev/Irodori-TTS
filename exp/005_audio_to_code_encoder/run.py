"""Prepare clips, extract Irodori refiner features, train zero-shot Audio->C encoders & evaluate."""

from __future__ import annotations

import argparse
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from exp.lib.data import (
    CharacterSampler,
    SpeakerDataset,
    evaluate_bank,
    load_frozen_codec,
    load_frozen_teacher,
    speaker_losses,
)
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, read_jsonl, setup_deterministic
from exp.lib.sparse import DenseWCBank, fit_code_topk_sae, sparse_encode_nnomp
from exp.lib.synthesis import acoustic_summary, save_wav, synthesize_from_tokens
from irodori_tts.palette_runtime import encode_reference

ROOT = Path(__file__).resolve().parent
EXP003 = ROOT.parent / "003_e2e_sparse_balanced"
ARTIFACTS = ROOT / "artifacts"
SEED = 20261206


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\u3040-\u30ff\u4e00-\u9fff]+", "_", name).strip("_")[:60]


def prepare_and_extract_refiner() -> None:
    """Build utterance manifest (12 train clips/joint char, 4 train clips/transfer char) and extract refiner stats."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    cohorts = read_json(EXP003 / "cohorts.json")
    joint_names = [r["character"] for r in cohorts["joint"]]
    transfer_names = [r["character"] for r in cohorts["transfer"]]

    by_char_train: dict[str, list[dict]] = defaultdict(list)
    all_set = set(joint_names) | set(transfer_names)
    for row in read_jsonl(DEFAULT_DATASET_ROOT / "manifest.jsonl"):
        if row["character_group"] in all_set and row["utterance_split"] == "train":
            by_char_train[row["character_group"]].append(row)

    manifest = {"joint": [], "transfer": []}
    for char_idx, char in enumerate(joint_names):
        clips = sorted(by_char_train[char], key=lambda r: abs(r["duration_seconds"] - 5.5))[:12]
        for clip_rank, r in enumerate(clips):
            manifest["joint"].append(
                {
                    "char_idx": char_idx,
                    "character": char,
                    "clip_rank": clip_rank,
                    "sample_id": r["sample_id"],
                    "audio_path": r["audio_path"],
                    "duration_seconds": r["duration_seconds"],
                }
            )
    for char_idx, char in enumerate(transfer_names):
        clips = sorted(by_char_train[char], key=lambda r: abs(r["duration_seconds"] - 5.5))[:4]
        for clip_rank, r in enumerate(clips):
            manifest["transfer"].append(
                {
                    "char_idx": char_idx,
                    "character": char,
                    "clip_rank": clip_rank,
                    "sample_id": r["sample_id"],
                    "audio_path": r["audio_path"],
                    "duration_seconds": r["duration_seconds"],
                }
            )
    atomic_json(ARTIFACTS / "clip_manifest.json", manifest)

    # Extract Irodori refiner mean + std (1536D) using cached latents directly!
    ds_all = SpeakerDataset(DEFAULT_DATASET_ROOT, joint_names + transfer_names, cache_mib=512)
    teacher, _ = load_frozen_teacher(ds_all, precision="bf16", device="cuda")

    by_sid = {r["sample_id"]: r["latent_path"] for r in read_jsonl(DEFAULT_DATASET_ROOT / "training_manifest.jsonl")}
    out = {}
    with torch.inference_mode():
        for split in ("joint", "transfer"):
            feats = []
            rows = manifest[split]
            for i, row in enumerate(rows):
                latent = torch.load(by_sid[row["sample_id"]], map_location="cpu", weights_only=True)
                if latent.ndim == 2:
                    latent = latent.unsqueeze(0)
                state = encode_reference(teacher, latent)  # (1, 1 + S, 768)
                mean_tok = state[0, 0].float()
                body = state[0, 1:].float()
                std_tok = body.std(dim=0) if body.shape[0] > 1 else torch.zeros_like(mean_tok)
                feats.append(torch.cat([mean_tok, std_tok], dim=0).cpu())
                if (i + 1) % 200 == 0 or i + 1 == len(rows):
                    print(f"[Refiner {split}] {i + 1}/{len(rows)}", flush=True)
            out[split] = torch.stack(feats, dim=0)
    save_file(out, str(ARTIFACTS / "refiner_embeddings.safetensors"))
    print("Saved refiner features to", ARTIFACTS / "refiner_embeddings.safetensors", flush=True)


def fit_ridge_to_code(
    X_train: torch.Tensor,
    Y_train: torch.Tensor,
    X_val_mean: torch.Tensor,
    Y_val: torch.Tensor,
    M_token: torch.Tensor,
    char_ids_train: list[int],
    alphas: tuple[float, ...] = (0.01, 0.1, 0.5, 1.0, 3.0, 10.0, 30.0, 100.0),
) -> tuple[torch.Tensor, torch.Tensor, float, dict]:
    """Closed-form Ridge regression with character-mean augmentation, selected by internal 5-fold CV."""
    # Standardize features on joint train only
    mean_x = X_train.mean(dim=0, keepdim=True)
    std_x = X_train.std(dim=0, keepdim=True).clamp_min(1e-6)
    Xn = (X_train - mean_x) / std_x

    # Add per-character mean rows so the regressor handles both 1-clip and multi-clip averages
    n_chars = int(max(char_ids_train)) + 1
    char_means_x = []
    char_targets_y = []
    cid_t = torch.tensor(char_ids_train, dtype=torch.long)
    for c in range(n_chars):
        m = cid_t == c
        char_means_x.append(Xn[m].mean(dim=0))
        char_targets_y.append(Y_train[m][0])
    Xc_mean = torch.stack(char_means_x, dim=0)
    Yc_mean = torch.stack(char_targets_y, dim=0)

    # 5-fold character CV on joint train (ZERO peeking at transfer!)
    perm = torch.randperm(n_chars, generator=torch.Generator().manual_seed(SEED))
    folds = torch.chunk(perm, 5)
    M_d = M_token.double().cpu()

    best_alpha, best_cv = alphas[0], float("inf")
    for alpha in alphas:
        errs = []
        for f_idx in range(5):
            va_chars = set(folds[f_idx].tolist())
            tr_mask = torch.tensor([c not in va_chars for c in char_ids_train])
            tr_c_idx = [c for c in range(n_chars) if c not in va_chars]
            va_c_idx = sorted(va_chars)

            X_fit = torch.cat([Xn[tr_mask], Xc_mean[tr_c_idx].repeat(3, 1)], dim=0).double()
            Y_fit = torch.cat([Y_train[tr_mask], Yc_mean[tr_c_idx].repeat(3, 1)], dim=0).double()
            G = X_fit.T @ X_fit
            reg = (G.diag().mean().clamp_min(1e-6) * alpha) * torch.eye(X_fit.shape[1], dtype=torch.float64)
            W_r = torch.linalg.solve(G + reg, X_fit.T @ Y_fit)
            pred = Xc_mean[va_c_idx].double() @ W_r
            err = ((pred - Yc_mean[va_c_idx].double()) @ M_d.T).square().mean().item()
            errs.append(err)
        cv = float(np.mean(errs))
        if cv < best_cv:
            best_cv = cv
            best_alpha = alpha

    # Refit on all 80 joint characters
    X_all = torch.cat([Xn, Xc_mean.repeat(3, 1)], dim=0).double()
    Y_all = torch.cat([Y_train, Yc_mean.repeat(3, 1)], dim=0).double()
    G = X_all.T @ X_all
    reg = (G.diag().mean().clamp_min(1e-6) * best_alpha) * torch.eye(X_all.shape[1], dtype=torch.float64)
    W_final = torch.linalg.solve(G + reg, X_all.T @ Y_all).float()

    # Evaluate on unseen transfer char means
    Xv_n = (X_val_mean - mean_x) / std_x
    pred_val = Xv_n @ W_final
    return W_final, (mean_x, std_x), best_alpha, {
        "best_alpha": best_alpha,
        "cv_token_mse": round(best_cv, 4),
        "transfer_code_r2": round(
            float(1.0 - (pred_val - Y_val).square().sum() / (Y_val - Yc_mean.mean(0, keepdim=True)).square().sum()), 4
        ),
        "transfer_token_r2": round(
            float(
                1.0
                - ((pred_val - Y_val) @ M_token.cpu().T).square().sum()
                / ((Y_val - Yc_mean.mean(0, keepdim=True)) @ M_token.cpu().T).square().sum()
            ),
            4,
        ),
    }


def refine_codes_fast(
    init_codes: torch.Tensor,
    frozen_W: torch.Tensor,
    transfer_ds: SpeakerDataset,
    teacher,
    *,
    steps_per_char: int = 30,
    lr: float = 0.015,
) -> torch.Tensor:
    """Fast test-time refinement starting from zero-shot predicted codes `c_0`."""
    bank = DenseWCBank(
        len(transfer_ds.names),
        tokens=frozen_W.shape[0],
        code_dim=frozen_W.shape[1],
        speaker_dim=frozen_W.shape[2],
        use_bias=False,
        frozen_basis=frozen_W,
    ).cuda()
    with torch.no_grad():
        for i in range(len(transfer_ds.names)):
            bank.codes[i].copy_(init_codes[i].cuda())

    opt = torch.optim.AdamW(bank.codes.parameters(), lr=lr, weight_decay=0.0)
    sampler = CharacterSampler(transfer_ds.splits["train"], SEED + 505)
    rng = torch.Generator(device="cuda").manual_seed(SEED + 506)
    loss_cfg = {"duration_weight": 0.1, "duration_huber_delta": 0.1}

    nchar, nutt = 4, 2
    steps_per_round = len(transfer_ds.names) // nchar
    t0 = time.perf_counter()
    for _ in range(steps_per_round * steps_per_char):
        chosen, indices, _ = sampler.next(nchar, nutt, steps_per_char)
        batch = transfer_ds.batch(indices, teacher)
        shape = batch["x0"].shape
        noise = torch.randn(shape, device="cuda", generator=rng)
        t = torch.randn(shape[0], device="cuda", generator=rng).sigmoid().clamp(0.001, 0.999)
        opt.zero_grad(set_to_none=True)
        tokens = bank(chosen).repeat_interleave(nutt, dim=0)
        losses = speaker_losses(teacher, batch, tokens.to(teacher.dtype), loss_cfg, noise=noise, t=t)
        loss = losses["loss"].view(nchar, nutt).mean(1).sum()
        loss.backward()
        for j in chosen:
            nn.utils.clip_grad_norm_([bank.codes[j]], 1.0, error_if_nonfinite=True)
        opt.step()
        for j in chosen:
            sampler.updates[j] += 1
    elapsed = time.perf_counter() - t0
    print(f"[Refine {steps_per_char} updates/char] total {elapsed:.1f}s ({elapsed/len(transfer_ds.names):.2f}s/char)", flush=True)
    return bank.code_matrix().detach().cpu()


def train_and_evaluate() -> None:
    setup_deterministic(SEED)
    cfg003 = read_json(EXP003 / "config.json")
    cohorts = read_json(EXP003 / "cohorts.json")
    manifest = read_json(ARTIFACTS / "clip_manifest.json")

    joint_names = [r["character"] for r in cohorts["joint"]]
    transfer_entries = cohorts["transfer"]
    transfer_names = [r["character"] for r in transfer_entries]

    jd = load_file(str(EXP003 / "checkpoints/joint_dense.safetensors"))
    td = load_file(str(EXP003 / "checkpoints/transfer_dense.safetensors"))
    C_joint = jd["C"].float()
    W_dense = jd["W"].float()
    C_trans = td["C"].float()

    # Metric factor M for W-weighted token MSE
    W_flat = W_dense.permute(1, 0, 2).reshape(cfg003["model"]["code_dim"], -1).double()
    eigvals, eigvecs = torch.linalg.eigh((W_flat @ W_flat.T).float())
    M_token = (eigvals.clamp_min(0.0).sqrt()[:, None] * eigvecs.T)

    ref_feats = load_file(str(ARTIFACTS / "refiner_embeddings.safetensors"))
    ecapa_feats = load_file(str(ARTIFACTS / "ecapa_embeddings.safetensors"))

    joint_cids = [r["char_idx"] for r in manifest["joint"]]
    trans_cids = [r["char_idx"] for r in manifest["transfer"]]
    Y_joint_clips = C_joint[joint_cids]

    def build_feature_views(ref_t: torch.Tensor, eca_t: torch.Tensor, cids: list[int], n_chars: int):
        cid_tensor = torch.tensor(cids, dtype=torch.long)
        # 1-clip (rank 0) and 4-clip average per character
        ref_1, ref_4, eca_1, eca_4 = [], [], [], []
        for c in range(n_chars):
            m = cid_tensor == c
            ref_1.append(ref_t[m][0])
            ref_4.append(ref_t[m].mean(dim=0))
            eca_1.append(eca_t[m][0])
            eca_4.append(F.normalize(eca_t[m].mean(dim=0), dim=0))
        return (
            torch.stack(ref_1),
            torch.stack(ref_4),
            torch.stack(eca_1),
            torch.stack(eca_4),
        )

    t_ref1, t_ref4, t_eca1, t_eca4 = build_feature_views(
        ref_feats["transfer"], ecapa_feats["transfer"], trans_cids, len(transfer_names)
    )

    # Concatenate normalized Refiner + ECAPA for fusion
    ref_scale = ref_feats["joint"].std().clamp_min(1e-6)
    eca_scale = ecapa_feats["joint"].std().clamp_min(1e-6)
    X_fus_j = torch.cat([ref_feats["joint"] / ref_scale, ecapa_feats["joint"] / eca_scale], dim=1)
    t_fus1 = torch.cat([t_ref1 / ref_scale, t_eca1 / eca_scale], dim=1)
    t_fus4 = torch.cat([t_ref4 / ref_scale, t_eca4 / eca_scale], dim=1)

    W_ref, st_ref, _, m_ref = fit_ridge_to_code(ref_feats["joint"], Y_joint_clips, t_ref4, C_trans, M_token, joint_cids)
    W_eca, st_eca, _, m_eca = fit_ridge_to_code(ecapa_feats["joint"], Y_joint_clips, t_eca4, C_trans, M_token, joint_cids)
    W_fus, st_fus, _, m_fus = fit_ridge_to_code(X_fus_j, Y_joint_clips, t_fus4, C_trans, M_token, joint_cids)

    print("=== ZERO-SHOT RIDGE ENCODER METRICS (4-clip transfer) ===", flush=True)
    print("  refiner:", m_ref)
    print("  ecapa  :", m_eca)
    print("  fusion :", m_fus)

    def predict(X: torch.Tensor, W_r: torch.Tensor, stats: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return ((X - stats[0]) / stats[1]) @ W_r

    pred_ref4 = predict(t_ref4, W_ref, st_ref)
    pred_eca4 = predict(t_eca4, W_eca, st_eca)
    pred_fus1 = predict(t_fus1, W_fus, st_fus)
    pred_fus4 = predict(t_fus4, W_fus, st_fus)

    # Fit 003's post-hoc SAE on joint C to map zero-shot codes into k=32 sparse Palette features via NN-OMP!
    scfg = cfg003["posthoc_sae"]
    sae, _ = fit_code_topk_sae(
        C_joint.cuda(),
        C_trans.cuda(),
        features=cfg003["model"]["features"],
        k=cfg003["model"]["k"],
        steps=scfg["steps"],
        batch_size=scfg["batch_size"],
        lr=scfg["lr"],
        eval_every=scfg["eval_every"],
        seed=cfg003["seed"] + 10,
    )

    transfer_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, transfer_names, cache_mib=512)
    teacher, tokenizer = load_frozen_teacher(transfer_ds, precision="bf16", device="cuda")
    codec = load_frozen_codec(transfer_ds, device="cuda")

    # Fast 30-step test-time refinement initialized from zero-shot fusion 4-clip prediction!
    refined30 = refine_codes_fast(pred_fus4, W_dense, transfer_ds, teacher, steps_per_char=30, lr=0.015)

    def to_sparse_tokens(codes_cpu: torch.Tensor) -> torch.Tensor:
        z = sparse_encode_nnomp(
            codes_cpu.cuda(), sae.decoder_rows(), sae.bias, k=cfg003["model"]["k"], metric_matrix=M_token.cuda()
        )
        c_hat = sae.decode(z)
        return torch.einsum("br,trd->btd", c_hat, W_dense.cuda()).detach()

    with torch.no_grad():
        cond_tokens = {
            "dense_wc_400step": torch.einsum("br,trd->btd", C_trans.cuda(), W_dense.cuda()),
            "zs_refiner4_nnomp_k32": to_sparse_tokens(pred_ref4),
            "zs_ecapa4_nnomp_k32": to_sparse_tokens(pred_eca4),
            "zs_fusion1_nnomp_k32": to_sparse_tokens(pred_fus1),
            "zs_fusion4_nnomp_k32": to_sparse_tokens(pred_fus4),
            "zs_fusion4_refine30_nnomp_k32": to_sparse_tokens(refined30),
        }

    # Evaluate held-out TEST FM MSE on all 16 unseen transfer characters
    tr = cfg003["training"]
    test_eval = {}
    for name, tokens in cond_tokens.items():
        test_eval[name] = evaluate_bank(
            teacher,
            transfer_ds,
            tokens,
            split="test",
            eval_batch_size=tr["eval_batch_size"],
            eval_timesteps=tuple(tr["eval_timesteps"]),
            duration_weight=tr["duration_weight"],
            duration_huber_delta=tr["duration_huber_delta"],
            seed=SEED + 999,
        )
        print(
            f"[TEST 16 unseen] {name:32s}: fm_mse={test_eval[name]['fm_mse']:.4f}, dur_mae={test_eval[name]['duration_frames_mae']:.2f}",
            flush=True,
        )

    # Synthesize all 16 unseen characters across all conditions (+ native_ref_1clip for reference!)
    manifest_all = read_jsonl(DEFAULT_DATASET_ROOT / "manifest.jsonl")
    by_char_test = {c: [] for c in transfer_names}
    for row in manifest_all:
        if row["character_group"] in by_char_test and row["utterance_split"] == "test":
            by_char_test[row["character_group"]].append(row)
    by_sid = {r["sample_id"]: r["latent_path"] for r in read_jsonl(DEFAULT_DATASET_ROOT / "training_manifest.jsonl")}
    enroll_first_sid = {
        r["character"]: r["sample_id"] for r in manifest["transfer"] if r["clip_rank"] == 0
    }

    syn_cfg = cfg003["synthesis"]
    cond_names = list(cond_tokens.keys()) + ["native_ref_1clip"]
    cases = []
    agg_f0 = {c: [] for c in cond_names}

    for idx, entry in enumerate(transfer_entries):
        char = entry["character"]
        slug = f"{idx:02d}_{entry['f0_band']}_{slugify(char)}"
        out_dir = ARTIFACTS / "listening" / slug
        out_dir.mkdir(parents=True, exist_ok=True)

        test_rows = sorted(by_char_test[char], key=lambda r: abs(r["duration_seconds"] - 5.0))[:4]
        gt_paths = []
        for j, r in enumerate(test_rows):
            wav, sr = sf.read(DEFAULT_DATASET_ROOT / r["audio_path"], dtype="float32", always_2d=True)
            p = out_dir / f"gt_real_{j}.wav"
            save_wav(p, wav.mean(axis=1), sr)
            gt_paths.append(str(p))

        # Native 1-clip reference tokens (variable length, Irodori native)
        with torch.inference_mode():
            lat = torch.load(by_sid[enroll_first_sid[char]], map_location="cpu", weights_only=True)
            if lat.ndim == 2:
                lat = lat.unsqueeze(0)
            native_tokens = encode_reference(teacher, lat)[0]  # (1+S, 768)

        fixed_frames = None
        cond_report = {}
        for cond in cond_names:
            toks = native_tokens if cond == "native_ref_1clip" else cond_tokens[cond][idx]
            wav, sr, frames = synthesize_from_tokens(
                teacher,
                tokenizer,
                codec,
                toks,
                syn_cfg["text"],
                seed=syn_cfg["seed"],
                steps=syn_cfg["steps"],
                cfg_scale=syn_cfg["cfg_scale"],
                max_seconds=syn_cfg["max_seconds"],
                fixed_frames=fixed_frames,
            )
            if fixed_frames is None:
                fixed_frames = frames
            p = out_dir / f"{cond}.wav"
            save_wav(p, wav, sr)
            ac = acoustic_summary(wav, sr)
            st = (
                abs(12.0 * np.log2(ac["f0_median_hz"] / entry["f0_median_hz"]))
                if ac["f0_median_hz"] is not None
                else None
            )
            if st is not None:
                agg_f0[cond].append(float(st))
            cond_report[cond] = {
                "wav": str(p),
                "f0_err_semitones": round(float(st), 2) if st is not None else None,
                "acoustics": ac,
            }

        cases.append(
            {
                "index": idx,
                "character": char,
                "f0_band": entry["f0_band"],
                "catalog_f0_hz": entry["f0_median_hz"],
                "slug": slug,
                "gt_wav": gt_paths[0],
                "gt_wavs": gt_paths,
                "conditions": cond_report,
            }
        )

    syn_summary = {
        "mean_scores": {
            c: {
                "mean_f0_err_semitones": round(float(np.mean(agg_f0[c])), 3),
                "median_f0_err_semitones": round(float(np.median(agg_f0[c])), 3),
            }
            for c in cond_names
        },
        "cases": cases,
    }
    atomic_json(ROOT / "synthesis_eval.json", syn_summary)
    atomic_json(
        ROOT / "results.json",
        {
            "ridge_metrics": {"refiner4": m_ref, "ecapa4": m_eca, "fusion4": m_fus},
            "heldout_test_metrics_transfer": test_eval,
            "synthesis_f0_summary": syn_summary["mean_scores"],
        },
    )
    print("\nSaved exp/005 results & synthesis_eval.json", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("extract", "eval"))
    args = parser.parse_args()
    if args.stage == "extract":
        prepare_and_extract_refiner()
    else:
        train_and_evaluate()


if __name__ == "__main__":
    main()
