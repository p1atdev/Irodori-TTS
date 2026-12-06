"""Train Proposed DisentangledMatryoshkaBank & run matched 32-char unseen transfer against 006 Baseline."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file, save_file
from scipy.stats import pearsonr
from torch import nn

from exp.lib.data import (
    CharacterSampler,
    SpeakerDataset,
    evaluate_bank,
    load_frozen_teacher,
    speaker_losses,
)
from exp.lib.f0_cohort import F0_BANDS, select_f0_balanced_cohort
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, read_jsonl, setup_deterministic
from exp.lib.sparse import (
    DisentangledMatryoshkaBank,
    MatryoshkaSparseDictionaryBank,
    concept_pair_alignment_loss,
)
from irodori_tts.palette_runtime import encode_reference

ROOT = Path(__file__).resolve().parent
EXP003 = ROOT.parent / "003_e2e_sparse_balanced"
EXP006 = ROOT.parent / "006_matryoshka_e2e_sparse"
CKPT = ROOT / "checkpoints"
ARTIFACTS = ROOT / "artifacts"


def annealed_k(round_idx: int, total_rounds: int, k_start: int, k_target: int, frac: float) -> int:
    anneal_rounds = max(1, int(round(total_rounds * frac)))
    if round_idx >= anneal_rounds:
        return k_target
    progress = round_idx / anneal_rounds
    val = k_target + 0.5 * (k_start - k_target) * (1.0 + math.cos(math.pi * progress))
    return max(k_target, int(round(val)))


def annealed_ste_slope(round_idx: int, total_rounds: int, frac: float, final_slope: float) -> float:
    anneal_rounds = max(1, int(round(total_rounds * frac)))
    if round_idx < anneal_rounds:
        return 1.0
    progress = (round_idx - anneal_rounds) / max(1, total_rounds - anneal_rounds)
    return final_slope + 0.5 * (1.0 - final_slope) * (1.0 + math.cos(math.pi * progress))


def _extract_char_concepts(args: tuple[str, list[str], str]) -> tuple[str, dict[str, float]]:
    char, rels, ds_root = args
    root = Path(ds_root)
    f0s, iqrs, centroids, flats = [], [], [], []
    for rel in rels:
        wav, sr = sf.read(str(root / rel), dtype="float32", always_2d=True)
        mono = wav.mean(axis=1)
        if sr != 24000:
            mono = librosa.resample(mono, orig_sr=sr, target_sr=24000)
            sr = 24000
        mono = mono[: sr * 5]
        f0 = librosa.yin(mono, fmin=60.0, fmax=580.0, sr=sr)
        v = f0[np.isfinite(f0) & (f0 > 65.0) & (f0 < 560.0)]
        if len(v) >= 5:
            f0s.append(float(np.median(v)))
            iqrs.append(float(np.percentile(v, 75) - np.percentile(v, 25)))
        centroids.append(float(np.median(librosa.feature.spectral_centroid(y=mono, sr=sr))))
        flats.append(float(np.median(librosa.feature.spectral_flatness(y=mono))))
    return char, {
        "log_f0": float(np.log2(np.median(f0s))) if f0s else float("nan"),
        "centroid_hz": float(np.median(centroids)),
        "log_flatness": float(np.log10(max(float(np.median(flats)), 1e-6))),
        "f0_iqr_hz": float(np.median(iqrs)) if iqrs else float("nan"),
    }


def build_joint_concept_targets(joint_names: list[str]) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Compute 4 orthogonalized acoustic concept z-scores on the 160 joint training characters.

    Attributes:
      0: log_f0 (pitch)
      1: residual_centroid (brightness orthogonalized against log_f0 via OLS on joint chars)
      2: log_flatness (breathiness / airiness proxy)
      3: f0_iqr_hz (intonation expressiveness)
    """
    cache = ARTIFACTS / "joint_concepts.json"
    if cache.exists():
        raw = read_json(cache)
    else:
        by_char: dict[str, list[dict]] = defaultdict(list)
        jset = set(joint_names)
        for row in read_jsonl(DEFAULT_DATASET_ROOT / "manifest.jsonl"):
            if row["character_group"] in jset and row["utterance_split"] == "train":
                by_char[row["character_group"]].append(row)
        tasks = [
            (c, [r["audio_path"] for r in sorted(by_char[c], key=lambda x: abs(x["duration_seconds"] - 5.0))[:3]], str(DEFAULT_DATASET_ROOT))
            for c in joint_names
        ]
        raw = {}
        with ProcessPoolExecutor(max_workers=8) as pool:
            for char, m in pool.map(_extract_char_concepts, tasks, chunksize=8):
                raw[char] = m
        atomic_json(cache, raw)

    log_f0 = np.array([raw[c]["log_f0"] for c in joint_names], dtype=np.float64)
    cent = np.array([raw[c]["centroid_hz"] for c in joint_names], dtype=np.float64)
    flat = np.array([raw[c]["log_flatness"] for c in joint_names], dtype=np.float64)
    iqr = np.array([raw[c]["f0_iqr_hz"] for c in joint_names], dtype=np.float64)

    # Fit OLS centroid ~ slope * log_f0 + intercept on valid joint chars to obtain pitch-orthogonal brightness!
    valid_fc = np.isfinite(log_f0) & np.isfinite(cent)
    slope, intercept = np.polyfit(log_f0[valid_fc], cent[valid_fc], 1)
    res_cent = cent - (slope * log_f0 + intercept)

    cols = [log_f0, res_cent, flat, iqr]
    z_cols, valid_cols = [], []
    stats = {"f0_centroid_ols": {"slope": float(slope), "intercept": float(intercept)}, "attributes": {}}
    names = ("log_f0", "residual_centroid", "log_flatness", "f0_iqr_hz")
    for name, arr in zip(names, cols):
        v = np.isfinite(arr)
        mu = float(np.mean(arr[v]))
        sd = float(np.std(arr[v]))
        z = np.where(v, (arr - mu) / max(sd, 1e-6), 0.0)
        z = np.clip(z, -3.0, 3.0)
        z_cols.append(z)
        valid_cols.append(v)
        stats["attributes"][name] = {"mean": round(mu, 4), "std": round(sd, 4)}

    targets = torch.tensor(np.stack(z_cols, axis=1), dtype=torch.float32)  # (N, 4)
    mask = torch.tensor(np.stack(valid_cols, axis=1), dtype=torch.bool)
    return targets, mask, stats


@torch.inference_mode()
def compute_native_anchor_bias(teacher, joint_ds: SpeakerDataset, tokens: int = 8) -> tuple[torch.Tensor, float]:
    """Compute F0-balanced native `speaker_norm` mean token mu_0 (T, 768) and native RMS."""
    t0s, bodies = [], []
    for i in range(len(joint_ds.names)):
        # Average over 2 train clips per character for a clean anchor
        for idx in joint_ds.splits["train"][i][:2]:
            row = joint_ds.rows[idx]
            lat = torch.load(row["latent_path"], map_location="cpu", weights_only=True)
            if lat.ndim == 2:
                lat = lat.unsqueeze(0)
            st = encode_reference(teacher, lat)[0].float().cpu()
            t0s.append(st[0])
            bodies.append(st[1:].mean(dim=0))
    t0 = torch.stack(t0s)
    bd = torch.stack(bodies)
    native_rms = float(t0.square().mean().sqrt().item())
    mu_0 = torch.cat([t0.mean(dim=0, keepdim=True), bd.mean(dim=0, keepdim=True).expand(tokens - 1, -1)], dim=0)
    print(f"Native anchor mu_0 computed: native_rms={native_rms:.4f}, mu0_rms={mu_0.square().mean().sqrt().item():.4f}", flush=True)
    return mu_0, native_rms


def train_proposed_joint(
    cfg: dict,
    joint_ds: SpeakerDataset,
    teacher,
    bank: DisentangledMatryoshkaBank,
    concept_targets: torch.Tensor,
    concept_mask: torch.Tensor,
) -> dict:
    tr = cfg["training"]
    mcfg = cfg["model"]
    nchar = tr["characters_per_batch"]
    nutt = tr["utterances_per_character"]
    target_updates = tr["joint_updates"]
    eval_every = tr["joint_eval_every"]
    steps_per_round = len(joint_ds.names) // nchar

    opt = torch.optim.AdamW(
        [
            {"params": bank.logits.parameters(), "lr": tr["logit_lr"]},
            {"params": [bank.dictionary, bank.proj], "lr": tr["dict_lr"]},
        ],
        weight_decay=tr["weight_decay"],
    )
    sampler = CharacterSampler(joint_ds.splits["train"], cfg["seed"])
    rng = torch.Generator(device="cuda").manual_seed(cfg["seed"] + 1)
    loss_cfg = {"duration_weight": tr["duration_weight"], "duration_huber_delta": tr["duration_huber_delta"]}
    w_c = float(mcfg["coarse_loss_weight"])
    w_ortho = float(mcfg["ortho_weight"])
    w_concept = float(mcfg["concept_weight"])
    anneal_rounds = max(1, int(round(target_updates * mcfg["k_anneal_fraction"])))

    c_targets_gpu = concept_targets.cuda()
    c_mask_gpu = concept_mask.cuda()

    best = {"loss": float("inf"), "round": 0, "state": None}
    history = []

    def run_eval(round_idx: int, step_idx: int) -> dict:
        bank.eval()
        with torch.no_grad():
            t_c, t_f, z_f = bank.forward_nested(range(len(joint_ds.names)), stopgrad_coarse=False)
        m_c = evaluate_bank(
            teacher, joint_ds, t_c, split="validation", eval_batch_size=tr["eval_batch_size"],
            eval_timesteps=tuple(tr["eval_timesteps"]), duration_weight=tr["duration_weight"],
            duration_huber_delta=tr["duration_huber_delta"], seed=cfg["seed"],
        )
        m_f = evaluate_bank(
            teacher, joint_ds, t_f, split="validation", eval_batch_size=tr["eval_batch_size"],
            eval_timesteps=tuple(tr["eval_timesteps"]), duration_weight=tr["duration_weight"],
            duration_huber_delta=tr["duration_huber_delta"], seed=cfg["seed"],
        )
        m_act = int((z_f[:, : mcfg["macro_features"]] > 0).any(dim=0).sum().item())
        f_act = int((z_f[:, mcfg["macro_features"] :] > 0).any(dim=0).sum().item())
        c_rms = float(t_c.square().mean().sqrt().item())
        f_rms = float(t_f.square().mean().sqrt().item())
        rec = {
            "round": round_idx,
            "step": step_idx,
            "coarse_k8_val": m_c,
            "full_k32_val": m_f,
            "macro_active": m_act,
            "fine_active": f_act,
            "coarse_rms": round(c_rms, 4),
            "full_rms": round(f_rms, 4),
        }
        if (round_idx >= anneal_rounds or round_idx == target_updates) and m_f["loss"] < best["loss"]:
            best["loss"] = m_f["loss"]
            best["round"] = round_idx
            best["state"] = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}
        history.append(rec)
        print(
            f"[joint proposed r={round_idx:3d}] k8 fm={m_c['fm_mse']:.4f} (rms={c_rms:.3f}) | "
            f"k32 fm={m_f['fm_mse']:.4f} (rms={f_rms:.3f}) | act={m_act}/{mcfg['macro_features']},{f_act}/{mcfg['features']-mcfg['macro_features']}",
            flush=True,
        )
        bank.train()
        return rec

    t0 = time.perf_counter()
    run_eval(0, 0)
    total_steps = steps_per_round * target_updates
    for step in range(1, total_steps + 1):
        round_now = (step - 1) // steps_per_round
        km = annealed_k(round_now, target_updates, mcfg["k_macro_anneal_start"], mcfg["k_macro"], mcfg["k_anneal_fraction"])
        kf = annealed_k(round_now, target_updates, mcfg["k_fine_anneal_start"], mcfg["k_fine"], mcfg["k_anneal_fraction"])
        slope = annealed_ste_slope(round_now, target_updates, mcfg["k_anneal_fraction"], mcfg["ste_final_slope"])

        chosen, indices, _ = sampler.next(nchar, nutt, target_updates)
        batch = joint_ds.batch(indices, teacher)
        shape = batch["x0"].shape
        noise = torch.randn(shape, device="cuda", generator=rng)
        t = torch.randn(shape[0], device="cuda", generator=rng).sigmoid().clamp(0.001, 0.999)

        opt.zero_grad(set_to_none=True)
        tok_c, tok_f, z_f = bank.forward_nested(
            chosen, k_macro_override=km, k_fine_override=kf, ste_slope_override=slope, stopgrad_coarse=True
        )
        loss_c = speaker_losses(
            teacher, batch, tok_c.repeat_interleave(nutt, dim=0).to(teacher.dtype), loss_cfg, noise=noise, t=t
        )["loss"].view(nchar, nutt).mean(1).sum()
        loss_f = speaker_losses(
            teacher, batch, tok_f.repeat_interleave(nutt, dim=0).to(teacher.dtype), loss_cfg, noise=noise, t=t
        )["loss"].view(nchar, nutt).mean(1).sum()

        loss_ortho = bank.orthogonality_loss() * nchar
        chosen_t = torch.tensor(chosen, device="cuda", dtype=torch.long)
        loss_concept = concept_pair_alignment_loss(
            z_f[:, : mcfg["macro_features"]], c_targets_gpu[chosen_t], c_mask_gpu[chosen_t]
        ) * nchar

        total_loss = w_c * loss_c + (1.0 - w_c) * loss_f + w_ortho * loss_ortho + w_concept * loss_concept
        total_loss.backward()

        for j in chosen:
            nn.utils.clip_grad_norm_([bank.logits[j]], tr["gradient_clip"], error_if_nonfinite=True)
        for p in (bank.dictionary, bank.proj):
            p.grad.div_(nchar)
        nn.utils.clip_grad_norm_([bank.dictionary, bank.proj], tr["gradient_clip"], error_if_nonfinite=True)
        opt.step()

        for j in chosen:
            sampler.updates[j] += 1
        if step % (steps_per_round * eval_every) == 0 or step == total_steps:
            run_eval(step // steps_per_round, step)

    elapsed = time.perf_counter() - t0
    bank.load_state_dict(best["state"])
    bank.eval()
    return {"elapsed_seconds": round(elapsed, 2), "best_round": best["round"], "history": history}


def train_paired_transfer(
    cfg: dict,
    transfer_ds: SpeakerDataset,
    teacher,
    baseline: MatryoshkaSparseDictionaryBank,
    proposed: DisentangledMatryoshkaBank,
) -> dict:
    """Matched 32-char unseen transfer on identical batches, noise, and timesteps (ZERO concept labels used!)."""
    tr = cfg["training"]
    mcfg = cfg["model"]
    nchar = tr["characters_per_batch"]
    nutt = tr["utterances_per_character"]
    target_updates = tr["transfer_updates"]
    eval_every = tr["transfer_eval_every"]
    steps_per_round = len(transfer_ds.names) // nchar

    opt_b = torch.optim.AdamW(baseline.logits.parameters(), lr=tr["logit_lr"], weight_decay=0.0)
    opt_p = torch.optim.AdamW(proposed.logits.parameters(), lr=tr["logit_lr"], weight_decay=0.0)
    sampler = CharacterSampler(transfer_ds.splits["train"], cfg["seed"] + 200)
    rng = torch.Generator(device="cuda").manual_seed(cfg["seed"] + 201)
    loss_cfg = {"duration_weight": tr["duration_weight"], "duration_huber_delta": tr["duration_huber_delta"]}
    anneal_rounds = max(1, int(round(target_updates * mcfg["k_anneal_fraction"])))

    best = {
        "baseline": {"loss": float("inf"), "round": 0, "state": None},
        "proposed": {"loss": float("inf"), "round": 0, "state": None},
    }
    history = []

    def run_eval(round_idx: int, step_idx: int) -> dict:
        baseline.eval()
        proposed.eval()
        with torch.no_grad():
            bc, bf = baseline.forward_nested(range(len(transfer_ds.names)))
            pc, pf, _ = proposed.forward_nested(range(len(transfer_ds.names)), stopgrad_coarse=False)
        ev = lambda emb: evaluate_bank(
            teacher, transfer_ds, emb, split="validation", eval_batch_size=tr["eval_batch_size"],
            eval_timesteps=tuple(tr["eval_timesteps"]), duration_weight=tr["duration_weight"],
            duration_huber_delta=tr["duration_huber_delta"], seed=cfg["seed"],
        )
        m_bc, m_bf, m_pc, m_pf = ev(bc), ev(bf), ev(pc), ev(pf)
        rec = {
            "round": round_idx,
            "step": step_idx,
            "baseline_k8": m_bc,
            "baseline_k32": m_bf,
            "proposed_k8": m_pc,
            "proposed_k32": m_pf,
        }
        if round_idx >= anneal_rounds or round_idx == target_updates:
            if m_bf["loss"] < best["baseline"]["loss"]:
                best["baseline"] = {
                    "loss": m_bf["loss"], "round": round_idx,
                    "state": {k: v.detach().cpu().clone() for k, v in baseline.state_dict().items()},
                }
            if m_pf["loss"] < best["proposed"]["loss"]:
                best["proposed"] = {
                    "loss": m_pf["loss"], "round": round_idx,
                    "state": {k: v.detach().cpu().clone() for k, v in proposed.state_dict().items()},
                }
        history.append(rec)
        print(
            f"[transfer r={round_idx:3d}] base k8={m_bc['fm_mse']:.4f}/k32={m_bf['fm_mse']:.4f} | "
            f"prop k8={m_pc['fm_mse']:.4f}/k32={m_pf['fm_mse']:.4f}",
            flush=True,
        )
        baseline.train()
        proposed.train()
        return rec

    t0 = time.perf_counter()
    run_eval(0, 0)
    total_steps = steps_per_round * target_updates
    for step in range(1, total_steps + 1):
        round_now = (step - 1) // steps_per_round
        km = annealed_k(round_now, target_updates, mcfg["k_macro_anneal_start"], mcfg["k_macro"], mcfg["k_anneal_fraction"])
        kf = annealed_k(round_now, target_updates, mcfg["k_fine_anneal_start"], mcfg["k_fine"], mcfg["k_anneal_fraction"])
        slope = annealed_ste_slope(round_now, target_updates, mcfg["k_anneal_fraction"], mcfg["ste_final_slope"])

        chosen, indices, _ = sampler.next(nchar, nutt, target_updates)
        batch = transfer_ds.batch(indices, teacher)
        shape = batch["x0"].shape
        noise = torch.randn(shape, device="cuda", generator=rng)
        t = torch.randn(shape[0], device="cuda", generator=rng).sigmoid().clamp(0.001, 0.999)

        # 1. Baseline transfer step (exact 006 formulation: 0.35 coarse + 0.65 full)
        opt_b.zero_grad(set_to_none=True)
        bc, bf = baseline.forward_nested(chosen, k_macro_override=km, k_fine_override=kf)
        lb_c = speaker_losses(
            teacher, batch, bc.repeat_interleave(nutt, dim=0).to(teacher.dtype), loss_cfg, noise=noise, t=t
        )["loss"].view(nchar, nutt).mean(1).sum()
        lb_f = speaker_losses(
            teacher, batch, bf.repeat_interleave(nutt, dim=0).to(teacher.dtype), loss_cfg, noise=noise, t=t
        )["loss"].view(nchar, nutt).mean(1).sum()
        (0.35 * lb_c + 0.65 * lb_f).backward()
        for j in chosen:
            nn.utils.clip_grad_norm_([baseline.logits[j]], tr["gradient_clip"], error_if_nonfinite=True)
        opt_b.step()

        # 2. Proposed transfer step (0.5 coarse + 0.5 stopgrad residual full; ZERO concept labels at transfer!)
        opt_p.zero_grad(set_to_none=True)
        pc, pf, _ = proposed.forward_nested(
            chosen, k_macro_override=km, k_fine_override=kf, ste_slope_override=slope, stopgrad_coarse=True
        )
        lp_c = speaker_losses(
            teacher, batch, pc.repeat_interleave(nutt, dim=0).to(teacher.dtype), loss_cfg, noise=noise, t=t
        )["loss"].view(nchar, nutt).mean(1).sum()
        lp_f = speaker_losses(
            teacher, batch, pf.repeat_interleave(nutt, dim=0).to(teacher.dtype), loss_cfg, noise=noise, t=t
        )["loss"].view(nchar, nutt).mean(1).sum()
        (0.5 * lp_c + 0.5 * lp_f).backward()
        for j in chosen:
            nn.utils.clip_grad_norm_([proposed.logits[j]], tr["gradient_clip"], error_if_nonfinite=True)
        opt_p.step()

        for j in chosen:
            sampler.updates[j] += 1
        if step % (steps_per_round * eval_every) == 0 or step == total_steps:
            run_eval(step // steps_per_round, step)

    elapsed = time.perf_counter() - t0
    baseline.load_state_dict(best["baseline"]["state"])
    proposed.load_state_dict(best["proposed"]["state"])
    baseline.eval()
    proposed.eval()
    return {
        "elapsed_seconds": round(elapsed, 2),
        "best_baseline_round": best["baseline"]["round"],
        "best_proposed_round": best["proposed"]["round"],
        "history": history,
    }


def main() -> None:
    cfg = read_json(ROOT / "config.json")
    setup_deterministic(cfg["seed"])
    CKPT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    f0_map = read_json(EXP003 / "artifacts/f0_catalog.json")
    cohorts006 = read_json(EXP006 / "cohorts.json")
    joint_entries = cohorts006["joint"]
    joint_names = [e["character"] for e in joint_entries]

    transfer_names = select_f0_balanced_cohort(
        f0_map,
        sae_split="validation",
        per_band=cfg["cohort"]["transfer_per_band"],
        salt=cfg["cohort"]["salt"],
        must_include=tuple(cfg["cohort"]["must_include_transfer"]),
    )
    assert set(joint_names).isdisjoint(transfer_names)
    transfer_entries = [{"character": c, **f0_map[c]} for c in transfer_names]
    atomic_json(
        ROOT / "cohorts.json",
        {"bands": [n for n, _, _ in F0_BANDS], "joint": joint_entries, "transfer": transfer_entries},
    )
    print(f"Exp 007: {len(joint_names)} joint chars (exact match to 006), {len(transfer_names)} unseen val transfer chars.", flush=True)

    concept_targets, concept_mask, concept_stats = build_joint_concept_targets(joint_names)
    atomic_json(ROOT / "concept_stats.json", concept_stats)

    joint_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, joint_names, cache_mib=cfg["training"]["tensor_cache_mib"])
    transfer_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, transfer_names, cache_mib=cfg["training"]["tensor_cache_mib"])
    teacher, _ = load_frozen_teacher(joint_ds, precision=cfg["training"]["precision"], device="cuda")

    mcfg = cfg["model"]
    mu_0, native_rms = compute_native_anchor_bias(teacher, joint_ds, tokens=mcfg["tokens"])

    proposed_joint = DisentangledMatryoshkaBank(
        len(joint_names),
        anchor_bias=mu_0,
        tokens=mcfg["tokens"],
        features=mcfg["features"],
        macro_features=mcfg["macro_features"],
        k_macro=mcfg["k_macro"],
        k_fine=mcfg["k_fine"],
        speaker_dim=mcfg["speaker_dim"],
        bottleneck_dim=mcfg["code_dim"],
        target_rms=mcfg["target_rms"],
        rms_headroom=mcfg["rms_headroom"],
        seed=cfg["seed"],
    ).cuda()

    joint_log = train_proposed_joint(cfg, joint_ds, teacher, proposed_joint, concept_targets, concept_mask)
    with torch.no_grad():
        _, _, z_pj = proposed_joint.forward_nested(range(len(joint_names)), stopgrad_coarse=False)
    save_file(
        {
            "logits": torch.stack(list(proposed_joint.logits)).detach().cpu(),
            "z_full": z_pj.detach().cpu(),
            "dictionary": proposed_joint.dictionary.detach().cpu(),
            "proj": proposed_joint.proj.detach().cpu(),
            "bias": proposed_joint.bias.detach().cpu(),
        },
        str(CKPT / "joint_proposed.safetensors"),
    )

    # Load 006 baseline frozen joint dictionary for matched 32-char unseen transfer
    base_j = load_file(str(EXP006 / "checkpoints/joint_matryoshka.safetensors"))
    baseline_transfer = MatryoshkaSparseDictionaryBank(
        len(transfer_names),
        tokens=mcfg["tokens"],
        features=mcfg["features"],
        macro_features=mcfg["macro_features"],
        k_macro=mcfg["k_macro"],
        k_fine=mcfg["k_fine"],
        speaker_dim=mcfg["speaker_dim"],
        bottleneck_dim=mcfg["code_dim"],
        init_mode="zero",
        use_bias=False,
        ste_negative_slope=1.0,
        seed=cfg["seed"] + 50,
        frozen_dict=base_j["dictionary"],
        frozen_proj=base_j["proj"],
    ).cuda()
    proposed_transfer = DisentangledMatryoshkaBank(
        len(transfer_names),
        anchor_bias=proposed_joint.bias.detach().cpu(),
        tokens=mcfg["tokens"],
        features=mcfg["features"],
        macro_features=mcfg["macro_features"],
        k_macro=mcfg["k_macro"],
        k_fine=mcfg["k_fine"],
        speaker_dim=mcfg["speaker_dim"],
        bottleneck_dim=mcfg["code_dim"],
        target_rms=mcfg["target_rms"],
        rms_headroom=mcfg["rms_headroom"],
        seed=cfg["seed"] + 50,
        frozen_dict=proposed_joint.dictionary.detach(),
        frozen_proj=proposed_joint.proj.detach(),
    ).cuda()

    transfer_log = train_paired_transfer(cfg, transfer_ds, teacher, baseline_transfer, proposed_transfer)

    with torch.no_grad():
        bc, bf = baseline_transfer.forward_nested(range(len(transfer_names)))
        bzc, bzf = baseline_transfer.nested_sparse_codes(ste=False)
        pc, pf, pzf = proposed_transfer.forward_nested(range(len(transfer_names)), stopgrad_coarse=False)

    save_file(
        {
            "z_coarse": bzc.detach().cpu(),
            "z_full": bzf.detach().cpu(),
            "dictionary": baseline_transfer.dictionary.detach().cpu(),
            "proj": baseline_transfer.proj.detach().cpu(),
        },
        str(CKPT / "transfer_baseline.safetensors"),
    )
    save_file(
        {
            "z_full": pzf.detach().cpu(),
            "dictionary": proposed_transfer.dictionary.detach().cpu(),
            "proj": proposed_transfer.proj.detach().cpu(),
            "bias": proposed_transfer.bias.detach().cpu(),
        },
        str(CKPT / "transfer_proposed.safetensors"),
    )
    save_file(
        {
            "baseline_k8": bc.detach().cpu().contiguous(),
            "baseline_k32": bf.detach().cpu().contiguous(),
            "proposed_k8": pc.detach().cpu().contiguous(),
            "proposed_k32": pf.detach().cpu().contiguous(),
        },
        str(CKPT / "transfer_condition_tokens.safetensors"),
    )

    tr = cfg["training"]
    cond_tokens = {"baseline_k8": bc, "baseline_k32": bf, "proposed_k8": pc, "proposed_k32": pf}
    test_eval = {}
    for name, tokens in cond_tokens.items():
        test_eval[name] = evaluate_bank(
            teacher, transfer_ds, tokens, split="test", eval_batch_size=tr["eval_batch_size"],
            eval_timesteps=tuple(tr["eval_timesteps"]), duration_weight=tr["duration_weight"],
            duration_huber_delta=tr["duration_huber_delta"], seed=cfg["seed"] + 999,
        )
        print(
            f"[TEST 32 unseen] {name:16s}: fm_mse={test_eval[name]['fm_mse']:.4f}, dur_mae={test_eval[name]['duration_frames_mae']:.2f}",
            flush=True,
        )

    # Measure Macro vs Fine probing on joint (160 chars) for both models
    def probe_split(z_mat: np.ndarray, targets_np: np.ndarray, mask_np: np.ndarray):
        attr_names = ("log_f0", "residual_centroid", "log_flatness", "f0_iqr_hz")
        out = {}
        M = mcfg["macro_features"]
        for a_i, aname in enumerate(attr_names):
            v = mask_np[:, a_i]
            y = targets_np[v, a_i]
            def best_in(sub, off):
                rows = []
                for j in range(sub.shape[1]):
                    col = sub[v, j]
                    if (col > 0).sum() < 6 or col.std() < 1e-8:
                        continue
                    r, _ = pearsonr(col, y)
                    if np.isfinite(r):
                        rows.append({"feature": int(j + off), "pearson_r": round(float(r), 4), "active": int((col > 0).sum())})
                rows.sort(key=lambda e: abs(e["pearson_r"]), reverse=True)
                return rows[:4]
            out[aname] = {"macro_top4": best_in(z_mat[:, :M], 0), "fine_top4": best_in(z_mat[:, M:], M)}
        return out

    t_np = concept_targets.numpy()
    m_np = concept_mask.numpy()
    probe_b = probe_split(base_j["z_full"].numpy(), t_np, m_np)
    probe_p = probe_split(z_pj.detach().cpu().numpy(), t_np, m_np)

    # Check subspace orthogonality cosine between D_macro and D_fine
    with torch.no_grad():
        dm_b = torch.nn.functional.normalize(base_j["dictionary"][: mcfg["macro_features"]], dim=1)
        df_b = torch.nn.functional.normalize(base_j["dictionary"][mcfg["macro_features"] :], dim=1)
        dm_p = proposed_joint.unit_dictionary()[: mcfg["macro_features"]].cpu()
        df_p = proposed_joint.unit_dictionary()[mcfg["macro_features"] :].cpu()
        ortho_stats = {
            "baseline_macro_fine_rms_cos": round(float((dm_b @ df_b.T).square().mean().sqrt().item()), 4),
            "proposed_macro_fine_rms_cos": round(float((dm_p @ df_p.T).square().mean().sqrt().item()), 4),
        }
    print("Subspace orthogonality (lower is better):", ortho_stats, flush=True)

    atomic_json(
        ROOT / "results.json",
        {
            "config": cfg,
            "native_rms": round(native_rms, 4),
            "joint_training_proposed": joint_log,
            "transfer_training": transfer_log,
            "subspace_orthogonality": ortho_stats,
            "joint_probing": {"baseline": probe_b, "proposed": probe_p},
            "heldout_test_metrics_32chars": test_eval,
        },
    )
    print("Saved exp/007 results.json", flush=True)


if __name__ == "__main__":
    main()
