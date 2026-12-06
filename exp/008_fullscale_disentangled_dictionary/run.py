"""Exp 008: Train Full-Scale 928-Char Disentangled Matryoshka Dictionary + 116-Char Val Transfer."""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file, save_file
from scipy.stats import pearsonr
from torch import nn
from torch.nn import functional as F

from exp.lib.data import (
    CharacterSampler,
    SpeakerDataset,
    evaluate_bank,
    load_frozen_teacher,
    speaker_losses,
    strip_batch_caption,
)
from exp.lib.f0_cohort import F0_BANDS
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, read_jsonl, setup_deterministic
from exp.lib.sparse import DisentangledMatryoshkaBank, concept_pair_alignment_loss
from exp.lib.steering_eval import (
    CONCEPT_NAMES,
    extract_voiced_acoustics,
    fit_orthogonal_concepts,
    transform_orthogonal_concepts,
)
from irodori_tts.palette_runtime import encode_reference

ROOT = Path(__file__).resolve().parent
EXP003 = ROOT.parent / "003_e2e_sparse_balanced"
EXP006 = ROOT.parent / "006_matryoshka_e2e_sparse"
EXP007 = ROOT.parent / "007_disentangled_matryoshka_steering"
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


def _extract_char_voiced_acoustics(args: tuple[str, list[str], str]) -> tuple[str, dict[str, float]]:
    char, rels, ds_root = args
    root = Path(ds_root)
    f0s, cents, flats, iqrs = [], [], [], []
    for rel in rels:
        wav, sr = sf.read(str(root / rel), dtype="float32", always_2d=True)
        mono = wav.mean(axis=1)[: sr * 6]
        va = extract_voiced_acoustics(mono, sr)
        if math.isfinite(va["f0_hz"]):
            f0s.append(va["f0_hz"])
            cents.append(va["voiced_centroid_hz"])
            flats.append(va["voiced_log_flatness"])
            iqrs.append(va["f0_iqr_st"])
    if not f0s:
        return char, {
            "f0_hz": float("nan"),
            "log_f0": float("nan"),
            "voiced_centroid_hz": float("nan"),
            "voiced_log_flatness": float("nan"),
            "f0_iqr_st": float("nan"),
        }
    med_f0 = float(np.median(f0s))
    return char, {
        "f0_hz": med_f0,
        "log_f0": float(math.log2(med_f0)),
        "voiced_centroid_hz": float(np.median(cents)),
        "voiced_log_flatness": float(np.median(flats)),
        "f0_iqr_st": float(np.median(iqrs)),
    }


def extract_all_char_acoustics(char_names: list[str], cache_path: Path) -> dict[str, dict[str, float]]:
    """Extract voiced-only acoustics from each character's `train` split clips (zero val/test leakage)."""
    if cache_path.exists():
        cached = read_json(cache_path)
        if all(c in cached for c in char_names):
            return cached
    by_char: dict[str, list[dict]] = defaultdict(list)
    cset = set(char_names)
    for row in read_jsonl(DEFAULT_DATASET_ROOT / "manifest.jsonl"):
        if row["character_group"] in cset and row["utterance_split"] == "train":
            by_char[row["character_group"]].append(row)
    tasks = [
        (
            c,
            [r["audio_path"] for r in sorted(by_char[c], key=lambda x: abs(x["duration_seconds"] - 5.0))[:3]],
            str(DEFAULT_DATASET_ROOT),
        )
        for c in char_names
    ]
    out: dict[str, dict[str, float]] = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for char, m in pool.map(_extract_char_voiced_acoustics, tasks, chunksize=16):
            out[char] = m
    atomic_json(cache_path, out)
    return out


def compute_band_weights(names: list[str], f0_map: dict[str, dict]) -> np.ndarray:
    """Inverse-frequency band weights normalized so mean weight across all characters = 1.0."""
    bands = [f0_map[c]["f0_band"] for c in names]
    counts = Counter(bands)
    n_total = len(names)
    n_bands = len(counts)
    w = np.array([n_total / (n_bands * counts[b]) for b in bands], dtype=np.float64)
    return w


@torch.inference_mode()
def compute_band_balanced_anchor(
    teacher,
    joint_ds: SpeakerDataset,
    band_weights: np.ndarray,
    tokens: int = 8,
) -> tuple[torch.Tensor, float]:
    """Compute F0-band-balanced native `speaker_norm` mean anchor mu_0 (T, 768) and native RMS."""
    t0_list, bd_list = [], []
    for i in range(len(joint_ds.names)):
        char_t0, char_bd = [], []
        for idx in joint_ds.splits["train"][i][:2]:
            row = joint_ds.rows[idx]
            lat = torch.load(row["latent_path"], map_location="cpu", weights_only=True)
            if lat.ndim == 2:
                lat = lat.unsqueeze(0)
            st = encode_reference(teacher, lat)[0].float().cpu()
            char_t0.append(st[0])
            char_bd.append(st[1:].mean(dim=0))
        t0_list.append(torch.stack(char_t0).mean(dim=0))
        bd_list.append(torch.stack(char_bd).mean(dim=0))
    t0 = torch.stack(t0_list)  # (N, 768)
    bd = torch.stack(bd_list)  # (N, 768)
    w = torch.tensor(band_weights / band_weights.sum(), dtype=torch.float32)[:, None]
    native_rms = float((w * t0.square().mean(dim=-1, keepdim=True)).sum().sqrt().item())
    t0_mean = (w * t0).sum(dim=0, keepdim=True)
    bd_mean = (w * bd).sum(dim=0, keepdim=True)
    mu_0 = torch.cat([t0_mean, bd_mean.expand(tokens - 1, -1)], dim=0)
    print(
        f"Band-balanced native anchor mu_0: native_rms={native_rms:.4f}, "
        f"mu0_rms={mu_0.square().mean().sqrt().item():.4f}",
        flush=True,
    )
    return mu_0, native_rms


@torch.no_grad()
def compute_geometry_diagnostics(bank: DisentangledMatryoshkaBank, num_chars: int) -> dict:
    """Measure all key geometric health metrics identified in Carbon's audit."""
    was_train = bank.training
    bank.eval()
    tc, tf, zf, rc_rms, rf_rms = bank.forward_nested(
        range(num_chars), stopgrad_coarse=False, return_raw_rms=True
    )
    M = bank.macro_features
    d = bank.unit_dictionary()
    dm, df = d[:M], d[M:]
    code_mf_cos = float((dm @ df.T).square().mean().sqrt().item())

    atoms = bank.effective_atoms()
    am, af = atoms[:M], atoms[M:]
    tok_mf_cos = float((am @ af.T).square().mean().sqrt().item())

    # DC ratio of delta_macro across characters: ||mean(delta_macro)||^2 / mean(||delta_macro||^2)
    z_m = zf[:, :M]
    delta_m = torch.einsum("br,trd->btd", z_m @ dm, bank.proj).flatten(1)
    dm_mean_e = float(delta_m.mean(dim=0).square().sum().item())
    dm_total_e = float(delta_m.square().sum(dim=1).mean().item())
    dc_ratio = dm_mean_e / max(dm_total_e, 1e-8)

    # Proj singular value conditioning
    proj_mat = bank.proj.detach().float().permute(1, 0, 2).reshape(bank.bottleneck_dim, -1)
    sv = torch.linalg.svdvals(proj_mat)
    s0 = float(sv[0].item())
    s_med = float(sv.median().item())
    s_min = float(sv[-1].item())

    # Opposite pole co-activations
    coact = 0
    for p in range(bank.num_bipolar_pairs):
        coact += int(((zf[:, 2 * p] > 0) & (zf[:, 2 * p + 1] > 0)).sum().item())

    m_act = int((zf[:, :M] > 0).any(dim=0).sum().item())
    f_act = int((zf[:, M:] > 0).any(dim=0).sum().item())

    if was_train:
        bank.train()
    return {
        "cal_coarse_rms": round(float(tc.square().mean().sqrt().item()), 4),
        "cal_full_rms": round(float(tf.square().mean().sqrt().item()), 4),
        "raw_coarse_rms": round(float(rc_rms.mean().item()), 4),
        "raw_full_rms": round(float(rf_rms.mean().item()), 4),
        "raw_full_rms_p90": round(float(torch.quantile(rf_rms.flatten(), 0.90).item()), 4),
        "code_macro_fine_rms_cos": round(code_mf_cos, 4),
        "token_macro_fine_rms_cos": round(tok_mf_cos, 4),
        "delta_macro_dc_ratio": round(dc_ratio, 4),
        "proj_s0_over_median": round(s0 / max(s_med, 1e-8), 3),
        "proj_cond_num": round(s0 / max(s_min, 1e-8), 3),
        "delta_bias_rms": round(float(bank.delta_bias.square().mean().sqrt().item()), 4),
        "macro_active": m_act,
        "fine_active": f_act,
        "opposite_pole_coactivations": coact,
    }


def train_fullscale_joint(
    cfg: dict,
    joint_ds: SpeakerDataset,
    teacher,
    bank: DisentangledMatryoshkaBank,
    concept_targets: torch.Tensor,
    concept_mask: torch.Tensor,
    band_weights: np.ndarray,
    monitor_indices: list[int],
) -> dict:
    tr = cfg["training"]
    mcfg = cfg["model"]
    nchar = tr["characters_per_batch"]
    nutt = tr["utterances_per_character"]
    target_updates = tr["joint_updates"]
    eval_every = tr["joint_eval_every"]
    strip_cap = bool(tr["strip_caption"])
    steps_per_round = len(joint_ds.names) // nchar
    assert len(joint_ds.names) % nchar == 0

    opt = torch.optim.AdamW(
        [
            {"params": bank.logits.parameters(), "lr": tr["logit_lr"], "weight_decay": 0.0},
            {"params": [bank.dictionary], "lr": tr["dict_lr"], "weight_decay": 0.0},
            {"params": [bank.proj], "lr": tr["dict_lr"], "weight_decay": tr["proj_weight_decay"]},
            {"params": [bank.delta_bias], "lr": tr["delta_bias_lr"], "weight_decay": 0.0},
        ],
    )
    shared_params = [bank.dictionary, bank.proj, bank.delta_bias]

    sampler = CharacterSampler(joint_ds.splits["train"], cfg["seed"])
    rng = torch.Generator(device="cuda").manual_seed(cfg["seed"] + 1)
    loss_cfg = {"duration_weight": tr["duration_weight"], "duration_huber_delta": tr["duration_huber_delta"]}

    w_c = float(mcfg["coarse_loss_weight"])
    w_ortho = float(mcfg["ortho_weight"])
    w_concept = float(mcfg["concept_weight"])
    w_rms = float(mcfg["rms_tether_weight"])
    tether_c = float(mcfg["rms_tether_coarse"])
    tether_f = float(mcfg["rms_tether_full"])
    anneal_rounds = max(1, int(round(target_updates * mcfg["k_anneal_fraction"])))

    c_targets_gpu = concept_targets.cuda()
    c_mask_gpu = concept_mask.cuda()
    w_band_gpu = torch.tensor(band_weights, dtype=torch.float32, device="cuda")

    best = {"loss": float("inf"), "round": 0, "state": None}
    history = []

    def run_eval(round_idx: int, step_idx: int) -> dict:
        bank.eval()
        with torch.no_grad():
            t_c, t_f, _ = bank.forward_nested(range(len(joint_ds.names)), stopgrad_coarse=False)
        geom = compute_geometry_diagnostics(bank, len(joint_ds.names))
        m_c = evaluate_bank(
            teacher,
            joint_ds,
            t_c,
            split="validation",
            eval_batch_size=tr["eval_batch_size"],
            eval_timesteps=tuple(tr["eval_timesteps"]),
            duration_weight=tr["duration_weight"],
            duration_huber_delta=tr["duration_huber_delta"],
            seed=cfg["seed"],
            strip_caption=strip_cap,
            char_indices=monitor_indices,
        )
        m_f = evaluate_bank(
            teacher,
            joint_ds,
            t_f,
            split="validation",
            eval_batch_size=tr["eval_batch_size"],
            eval_timesteps=tuple(tr["eval_timesteps"]),
            duration_weight=tr["duration_weight"],
            duration_huber_delta=tr["duration_huber_delta"],
            seed=cfg["seed"],
            strip_caption=strip_cap,
            char_indices=monitor_indices,
        )
        rec = {
            "round": round_idx,
            "step": step_idx,
            "coarse_k8_val_160": m_c,
            "full_k32_val_160": m_f,
            "geometry": geom,
        }
        if (round_idx >= anneal_rounds or round_idx == target_updates) and m_f["loss"] < best["loss"]:
            best["loss"] = m_f["loss"]
            best["round"] = round_idx
            best["state"] = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}
        history.append(rec)
        print(
            f"[joint928 r={round_idx:3d}] k8 fm={m_c['fm_mse']:.4f} | k32 fm={m_f['fm_mse']:.4f} | "
            f"rms cal={geom['cal_full_rms']:.3f} raw={geom['raw_full_rms']:.3f} | "
            f"tok_cos={geom['token_macro_fine_rms_cos']:.4f} dc={geom['delta_macro_dc_ratio']:.3f} | "
            f"act={geom['macro_active']}/{mcfg['macro_features']},{geom['fine_active']}/{mcfg['features']-mcfg['macro_features']}",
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
        if strip_cap:
            batch = strip_batch_caption(batch)
        shape = batch["x0"].shape
        noise = torch.randn(shape, device="cuda", generator=rng)
        t = torch.randn(shape[0], device="cuda", generator=rng).sigmoid().clamp(0.001, 0.999)

        opt.zero_grad(set_to_none=True)
        tok_c, tok_f, z_f, rc_rms, rf_rms = bank.forward_nested(
            chosen,
            k_macro_override=km,
            k_fine_override=kf,
            ste_slope_override=slope,
            stopgrad_coarse=True,
            return_raw_rms=True,
        )
        loss_c_per = speaker_losses(
            teacher, batch, tok_c.repeat_interleave(nutt, dim=0).to(teacher.dtype), loss_cfg, noise=noise, t=t
        )["loss"].view(nchar, nutt).mean(1)
        loss_f_per = speaker_losses(
            teacher, batch, tok_f.repeat_interleave(nutt, dim=0).to(teacher.dtype), loss_cfg, noise=noise, t=t
        )["loss"].view(nchar, nutt).mean(1)

        chosen_t = torch.tensor(chosen, device="cuda", dtype=torch.long)
        loss_concept_per = concept_pair_alignment_loss(
            z_f[:, : mcfg["macro_features"]], c_targets_gpu[chosen_t], c_mask_gpu[chosen_t], per_sample=True
        )
        loss_rms_per = F.relu(rc_rms - tether_c).square().mean(dim=1) + F.relu(rf_rms - tether_f).square().mean(dim=1)

        # Band-balanced weighting on per-character losses; shared params receive band-balanced grad,
        # while each character's own logits[j] is unscaled by 1/w_band[j] right after backward!
        wb = w_band_gpu[chosen_t]
        per_char_loss = w_c * loss_c_per + (1.0 - w_c) * loss_f_per + w_concept * loss_concept_per + w_rms * loss_rms_per
        loss_ortho = bank.orthogonality_loss(token_space=True) * nchar
        total_loss = (wb * per_char_loss).sum() + w_ortho * loss_ortho
        total_loss.backward()

        for j in chosen:
            bank.logits[j].grad.div_(float(band_weights[j]))
            nn.utils.clip_grad_norm_([bank.logits[j]], tr["gradient_clip"], error_if_nonfinite=True)
        for p in shared_params:
            p.grad.div_(nchar)
        nn.utils.clip_grad_norm_(shared_params, tr["gradient_clip"], error_if_nonfinite=True)
        opt.step()

        for j in chosen:
            sampler.updates[j] += 1
        if step % (steps_per_round * eval_every) == 0 or step == total_steps:
            run_eval(step // steps_per_round, step)
            # Save rolling checkpoint so long runs are resilient
            if best["state"] is not None:
                torch.save(best["state"], CKPT / "joint_fullscale_best.pt")

    elapsed = time.perf_counter() - t0
    bank.load_state_dict(best["state"])
    bank.eval()
    return {"elapsed_seconds": round(elapsed, 2), "best_round": best["round"], "history": history}


def train_val116_transfer(
    cfg: dict,
    val_ds: SpeakerDataset,
    teacher,
    bank: DisentangledMatryoshkaBank,
    val_concept_targets: torch.Tensor,
    val_concept_mask: torch.Tensor,
) -> dict:
    """Transfer on ALL 116 unseen validation characters with self-contained acoustic warm-start."""
    tr = cfg["training"]
    mcfg = cfg["model"]
    nchar = tr["transfer_characters_per_batch"]
    nutt = tr["utterances_per_character"]
    target_updates = tr["transfer_updates"]
    eval_every = tr["transfer_eval_every"]
    strip_cap = bool(tr["strip_caption"])
    steps_per_round = len(val_ds.names) // nchar
    assert len(val_ds.names) % nchar == 0

    opt = torch.optim.AdamW(bank.logits.parameters(), lr=tr["logit_lr"], weight_decay=0.0)
    sampler = CharacterSampler(val_ds.splits["train"], cfg["seed"] + 200)
    rng = torch.Generator(device="cuda").manual_seed(cfg["seed"] + 201)
    loss_cfg = {"duration_weight": tr["duration_weight"], "duration_huber_delta": tr["duration_huber_delta"]}

    w_c = float(mcfg["coarse_loss_weight"])
    w_concept = float(mcfg["transfer_concept_weight"])
    w_rms = float(mcfg["rms_tether_weight"])
    tether_c = float(mcfg["rms_tether_coarse"])
    tether_f = float(mcfg["rms_tether_full"])
    anneal_rounds = max(1, int(round(target_updates * mcfg["k_anneal_fraction"])))

    c_targets_gpu = val_concept_targets.cuda()
    c_mask_gpu = val_concept_mask.cuda()

    best = {"loss": float("inf"), "round": 0, "state": None}
    history = []

    def run_eval(round_idx: int, step_idx: int) -> dict:
        bank.eval()
        with torch.no_grad():
            pc, pf, pzf, rc_rms, rf_rms = bank.forward_nested(
                range(len(val_ds.names)), stopgrad_coarse=False, return_raw_rms=True
            )
        m_c = evaluate_bank(
            teacher,
            val_ds,
            pc,
            split="validation",
            eval_batch_size=tr["eval_batch_size"],
            eval_timesteps=tuple(tr["eval_timesteps"]),
            duration_weight=tr["duration_weight"],
            duration_huber_delta=tr["duration_huber_delta"],
            seed=cfg["seed"],
            strip_caption=strip_cap,
        )
        m_f = evaluate_bank(
            teacher,
            val_ds,
            pf,
            split="validation",
            eval_batch_size=tr["eval_batch_size"],
            eval_timesteps=tuple(tr["eval_timesteps"]),
            duration_weight=tr["duration_weight"],
            duration_huber_delta=tr["duration_huber_delta"],
            seed=cfg["seed"],
            strip_caption=strip_cap,
        )
        guided_act = [int((pzf[:, j] > 0).sum().item()) for j in range(8)]
        rec = {
            "round": round_idx,
            "step": step_idx,
            "val116_k8": m_c,
            "val116_k32": m_f,
            "cal_full_rms": round(float(pf.square().mean().sqrt().item()), 4),
            "raw_full_rms": round(float(rf_rms.mean().item()), 4),
            "guided_active_counts": guided_act,
        }
        if (round_idx >= anneal_rounds or round_idx == target_updates) and m_f["loss"] < best["loss"]:
            best["loss"] = m_f["loss"]
            best["round"] = round_idx
            best["state"] = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}
        history.append(rec)
        print(
            f"[val116 transfer r={round_idx:3d}] k8 fm={m_c['fm_mse']:.4f} | k32 fm={m_f['fm_mse']:.4f} | "
            f"rms cal={rec['cal_full_rms']:.3f} raw={rec['raw_full_rms']:.3f} | guided={guided_act}",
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
        batch = val_ds.batch(indices, teacher)
        if strip_cap:
            batch = strip_batch_caption(batch)
        shape = batch["x0"].shape
        noise = torch.randn(shape, device="cuda", generator=rng)
        t = torch.randn(shape[0], device="cuda", generator=rng).sigmoid().clamp(0.001, 0.999)

        opt.zero_grad(set_to_none=True)
        pc, pf, zf, rc_rms, rf_rms = bank.forward_nested(
            chosen,
            k_macro_override=km,
            k_fine_override=kf,
            ste_slope_override=slope,
            stopgrad_coarse=True,
            return_raw_rms=True,
        )
        lp_c = speaker_losses(
            teacher, batch, pc.repeat_interleave(nutt, dim=0).to(teacher.dtype), loss_cfg, noise=noise, t=t
        )["loss"].view(nchar, nutt).mean(1).sum()
        lp_f = speaker_losses(
            teacher, batch, pf.repeat_interleave(nutt, dim=0).to(teacher.dtype), loss_cfg, noise=noise, t=t
        )["loss"].view(nchar, nutt).mean(1).sum()
        chosen_t = torch.tensor(chosen, device="cuda", dtype=torch.long)
        l_concept = concept_pair_alignment_loss(
            zf[:, : mcfg["macro_features"]], c_targets_gpu[chosen_t], c_mask_gpu[chosen_t], per_sample=True
        ).sum()
        l_rms = (
            F.relu(rc_rms - tether_c).square().mean(dim=1) + F.relu(rf_rms - tether_f).square().mean(dim=1)
        ).sum()

        (w_c * lp_c + (1.0 - w_c) * lp_f + w_concept * l_concept + w_rms * l_rms).backward()
        for j in chosen:
            nn.utils.clip_grad_norm_([bank.logits[j]], tr["gradient_clip"], error_if_nonfinite=True)
        opt.step()

        for j in chosen:
            sampler.updates[j] += 1
        if step % (steps_per_round * eval_every) == 0 or step == total_steps:
            run_eval(step // steps_per_round, step)

    elapsed = time.perf_counter() - t0
    bank.load_state_dict(best["state"])
    bank.eval()
    return {"elapsed_seconds": round(elapsed, 2), "best_round": best["round"], "history": history}


def main() -> None:
    cfg = read_json(ROOT / "config.json")
    setup_deterministic(cfg["seed"])
    CKPT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    f0_map = read_json(EXP003 / "artifacts/f0_catalog.json")
    joint_names = sorted([c for c, v in f0_map.items() if v["sae_split"] == "train"])
    val_names = sorted([c for c, v in f0_map.items() if v["sae_split"] == "validation"])
    assert len(joint_names) == 928 and len(val_names) == 116
    assert set(joint_names).isdisjoint(val_names)

    # Track the exact 160-char monitor subset (from 006/007) and 32-char subset (from 007)
    cohorts006 = read_json(EXP006 / "cohorts.json")
    cohorts007 = read_json(EXP007 / "cohorts.json")
    monitor_names = [e["character"] for e in cohorts006["joint"]]
    monitor_indices = [joint_names.index(c) for c in monitor_names]
    exp007_val32_names = [e["character"] for e in cohorts007["transfer"]]
    assert all(c in val_names for c in exp007_val32_names)

    atomic_json(
        ROOT / "cohorts.json",
        {
            "bands": [n for n, _, _ in F0_BANDS],
            "joint_count": len(joint_names),
            "validation_count": len(val_names),
            "joint": [{"character": c, **f0_map[c]} for c in joint_names],
            "validation": [{"character": c, **f0_map[c]} for c in val_names],
            "exp007_val32": exp007_val32_names,
        },
    )
    print(f"Exp 008: {len(joint_names)} train chars, {len(val_names)} validation chars (test 116 sealed).", flush=True)

    # 1. Extract voiced-only acoustics & fit band-balanced sequentially orthogonalized concepts on 928 train chars
    joint_raw = extract_all_char_acoustics(joint_names, ARTIFACTS / "joint928_voiced_acoustics.json")
    val_raw = extract_all_char_acoustics(val_names, ARTIFACTS / "val116_voiced_acoustics.json")

    band_weights = compute_band_weights(joint_names, f0_map)
    concept_fit = fit_orthogonal_concepts([joint_raw[c] for c in joint_names], band_weights)
    j_targets_np, j_mask_np, _ = transform_orthogonal_concepts([joint_raw[c] for c in joint_names], concept_fit)
    v_targets_np, v_mask_np, _ = transform_orthogonal_concepts([val_raw[c] for c in val_names], concept_fit)

    # Verify target cross-correlations on weighted 928 training set
    wn = band_weights / band_weights.sum()
    corr_mat = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            valid = j_mask_np[:, i] & j_mask_np[:, j]
            wi = wn[valid] / wn[valid].sum()
            xi, xj = j_targets_np[valid, i], j_targets_np[valid, j]
            mi, mj = float(np.sum(wi * xi)), float(np.sum(wi * xj))
            si = math.sqrt(float(np.sum(wi * (xi - mi) ** 2)))
            sj = math.sqrt(float(np.sum(wi * (xj - mj) ** 2)))
            corr_mat[i, j] = round(float(np.sum(wi * (xi - mi) * (xj - mj)) / max(si * sj, 1e-8)), 4)
    concept_fit["weighted_target_corr"] = corr_mat.tolist()
    atomic_json(ROOT / "concept_stats.json", concept_fit)
    print("Weighted target correlation matrix (4x4):", corr_mat.tolist(), flush=True)

    joint_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, joint_names, cache_mib=cfg["training"]["tensor_cache_mib"])
    val_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, val_names, cache_mib=2048)
    teacher, _ = load_frozen_teacher(joint_ds, precision=cfg["training"]["precision"], device="cuda")

    mcfg = cfg["model"]
    joint_ckpt_path = CKPT / "joint_fullscale.safetensors"
    if joint_ckpt_path.exists():
        print("Found existing joint_fullscale.safetensors — loading for transfer!", flush=True)
        j_saved = load_file(str(joint_ckpt_path))
        native_rms = float(j_saved["native_rms"].item())
        joint_bank = DisentangledMatryoshkaBank(
            len(joint_names),
            anchor_bias=j_saved["anchor_bias"],
            tokens=mcfg["tokens"],
            features=mcfg["features"],
            macro_features=mcfg["macro_features"],
            k_macro=mcfg["k_macro"],
            k_fine=mcfg["k_fine"],
            speaker_dim=mcfg["speaker_dim"],
            bottleneck_dim=mcfg["code_dim"],
            target_rms=mcfg["target_rms"],
            rms_headroom=mcfg["rms_headroom"],
            learnable_delta_bias=mcfg["learnable_delta_bias"],
            num_bipolar_pairs=mcfg["num_bipolar_pairs"],
            seed=cfg["seed"],
        ).cuda()
        with torch.no_grad():
            joint_bank.dictionary.copy_(j_saved["dictionary"].cuda())
            joint_bank.proj.copy_(j_saved["proj"].cuda())
            joint_bank.delta_bias.copy_(j_saved["delta_bias"].cuda())
            for i in range(len(joint_names)):
                joint_bank.logits[i].copy_(j_saved["logits"][i].cuda())
        joint_bank.eval()
        joint_log = {"resumed_from_checkpoint": True}
    else:
        mu_0, native_rms = compute_band_balanced_anchor(teacher, joint_ds, band_weights, tokens=mcfg["tokens"])
        joint_bank = DisentangledMatryoshkaBank(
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
            learnable_delta_bias=mcfg["learnable_delta_bias"],
            num_bipolar_pairs=mcfg["num_bipolar_pairs"],
            seed=cfg["seed"],
        ).cuda()
        joint_log = train_fullscale_joint(
            cfg,
            joint_ds,
            teacher,
            joint_bank,
            torch.from_numpy(j_targets_np),
            torch.from_numpy(j_mask_np),
            band_weights,
            monitor_indices,
        )
        with torch.no_grad():
            _, _, z_j = joint_bank.forward_nested(range(len(joint_names)), stopgrad_coarse=False)
        save_file(
            {
                "logits": torch.stack(list(joint_bank.logits)).detach().cpu(),
                "z_full": z_j.detach().cpu(),
                "dictionary": joint_bank.dictionary.detach().cpu(),
                "proj": joint_bank.proj.detach().cpu(),
                "anchor_bias": joint_bank.bias.detach().cpu(),
                "delta_bias": joint_bank.delta_bias.detach().cpu(),
                "effective_bias": joint_bank.effective_bias().detach().cpu(),
                "native_rms": torch.tensor([native_rms], dtype=torch.float32),
            },
            str(joint_ckpt_path),
        )

    final_geom = compute_geometry_diagnostics(joint_bank, len(joint_names))
    print("Final 928-char dictionary geometry:", final_geom, flush=True)

    # Transfer onto ALL 116 unseen validation characters with frozen effective_bias, dictionary, proj
    val_bank = DisentangledMatryoshkaBank(
        len(val_names),
        anchor_bias=joint_bank.effective_bias().detach().cpu(),
        tokens=mcfg["tokens"],
        features=mcfg["features"],
        macro_features=mcfg["macro_features"],
        k_macro=mcfg["k_macro"],
        k_fine=mcfg["k_fine"],
        speaker_dim=mcfg["speaker_dim"],
        bottleneck_dim=mcfg["code_dim"],
        target_rms=mcfg["target_rms"],
        rms_headroom=mcfg["rms_headroom"],
        learnable_delta_bias=False,
        num_bipolar_pairs=mcfg["num_bipolar_pairs"],
        seed=cfg["seed"] + 50,
        frozen_dict=joint_bank.dictionary.detach(),
        frozen_proj=joint_bank.proj.detach(),
    ).cuda()

    transfer_log = train_val116_transfer(
        cfg,
        val_ds,
        teacher,
        val_bank,
        torch.from_numpy(v_targets_np),
        torch.from_numpy(v_mask_np),
    )

    with torch.no_grad():
        vc, vf, vzf = val_bank.forward_nested(range(len(val_names)), stopgrad_coarse=False)
        _, _, jzf = joint_bank.forward_nested(range(len(joint_names)), stopgrad_coarse=False)

    save_file(
        {
            "logits": torch.stack(list(val_bank.logits)).detach().cpu(),
            "z_full": vzf.detach().cpu(),
            "dictionary": val_bank.dictionary.detach().cpu(),
            "proj": val_bank.proj.detach().cpu(),
            "effective_bias": val_bank.effective_bias().detach().cpu(),
        },
        str(CKPT / "val116_transfer.safetensors"),
    )
    save_file(
        {
            "fullscale_k8": vc.detach().cpu().contiguous(),
            "fullscale_k32": vf.detach().cpu().contiguous(),
        },
        str(CKPT / "val116_condition_tokens.safetensors"),
    )

    # Evaluate held-out test utterances on ALL 116 val chars + exact 007 32-char subset
    tr = cfg["training"]
    val32_indices = [val_names.index(c) for c in exp007_val32_names]
    test_eval = {}
    for label, idxs in (("all116", None), ("val32_matched007", val32_indices)):
        test_eval[label] = {}
        for cname, toks in (("fullscale_k8", vc), ("fullscale_k32", vf)):
            m = evaluate_bank(
                teacher,
                val_ds,
                toks,
                split="test",
                eval_batch_size=tr["eval_batch_size"],
                eval_timesteps=tuple(tr["eval_timesteps"]),
                duration_weight=tr["duration_weight"],
                duration_huber_delta=tr["duration_huber_delta"],
                seed=cfg["seed"] + 999,
                strip_caption=bool(tr["strip_caption"]),
                char_indices=idxs,
            )
            test_eval[label][cname] = m
            print(f"[TEST {label:16s}] {cname:14s}: fm_mse={m['fm_mse']:.4f}, dur_mae={m['duration_frames_mae']:.2f}", flush=True)

    # Guided slot probing on 928 joint & 116 val (signed s_a = z[:, 2a] - z[:, 2a+1] vs 4 concepts)
    def probe_bipolar(z_np: np.ndarray, t_np: np.ndarray, m_np: np.ndarray) -> dict:
        s_mat = np.stack([z_np[:, 2 * a] - z_np[:, 2 * a + 1] for a in range(4)], axis=1)
        out = {}
        for a, aname in enumerate(CONCEPT_NAMES):
            row = {}
            for b, bname in enumerate(CONCEPT_NAMES):
                v = m_np[:, b]
                r, _ = pearsonr(s_mat[v, a], t_np[v, b]) if s_mat[v, a].std() > 1e-8 else (0.0, 1.0)
                row[bname] = round(float(r), 4)
            out[f"pair_{a}_{aname}"] = {
                "correlations": row,
                "pos_active": int((z_np[:, 2 * a] > 0).sum()),
                "neg_active": int((z_np[:, 2 * a + 1] > 0).sum()),
                "signed_std": round(float(s_mat[:, a].std()), 4),
            }
        return out

    probing = {
        "joint928": probe_bipolar(jzf.cpu().numpy(), j_targets_np, j_mask_np),
        "val116": probe_bipolar(vzf.cpu().numpy(), v_targets_np, v_mask_np),
    }

    atomic_json(
        ROOT / "results.json",
        {
            "config": cfg,
            "native_rms": round(native_rms, 4),
            "final_geometry": final_geom,
            "joint_training": joint_log,
            "transfer_training": transfer_log,
            "heldout_test_metrics": test_eval,
            "bipolar_probing": probing,
        },
    )
    print("Saved exp/008 results.json", flush=True)


if __name__ == "__main__":
    main()
