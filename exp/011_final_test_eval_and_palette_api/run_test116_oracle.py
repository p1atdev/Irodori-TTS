"""Run exact `exp/008` 240-round multi-clip transfer upper bound (`oracle_multiclip_k32`) on sealed `test116`.

Freezes `exp/008` canonical dictionary (`dictionary`, `proj`, `effective_bias`) and optimizes per-character
sparse logits on `sae_split == "test"` (`utterance_split == "train"`), selecting the best checkpoint on
`utterance_split == "validation"` (never touching `utterance_split == "test"`).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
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
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, setup_deterministic
from exp.lib.sparse import DisentangledMatryoshkaBank, concept_pair_alignment_loss
from exp.lib.steering_eval import transform_orthogonal_concepts

ROOT = Path(__file__).resolve().parent
EXP008 = ROOT.parent / "008_fullscale_disentangled_dictionary"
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


def main() -> None:
    out_ckpt = CKPT / "test116_oracle_transfer.safetensors"
    if out_ckpt.exists():
        print(f"Found existing {out_ckpt}, skipping oracle transfer.", flush=True)
        return

    CKPT.mkdir(parents=True, exist_ok=True)
    cfg008 = read_json(EXP008 / "config.json")
    cohorts = read_json(ROOT / "test116_cohorts.json")
    cstats = read_json(EXP008 / "concept_stats.json")
    char_va = read_json(ARTIFACTS / "test116_voiced_acoustics.json")

    mcfg = cfg008["model"]
    tr = cfg008["training"]
    seed = cfg008["seed"] + 2026
    setup_deterministic(seed)

    test_names = [e["character"] for e in cohorts["test"]]
    assert len(test_names) == 116
    t_targets_np, t_mask_np, _ = transform_orthogonal_concepts([char_va[c] for c in test_names], cstats)

    j008 = load_file(str(EXP008 / "checkpoints/joint_fullscale.safetensors"))
    test_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, test_names, cache_mib=512)
    teacher, _ = load_frozen_teacher(test_ds, precision=tr["precision"], device="cuda")

    bank = DisentangledMatryoshkaBank(
        len(test_names),
        anchor_bias=j008["effective_bias"].cuda(),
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
        frozen_dict=j008["dictionary"].cuda(),
        frozen_proj=j008["proj"].cuda(),
        seed=seed,
    ).cuda()

    opt = torch.optim.AdamW(
        [{"params": list(bank.logits.parameters()), "lr": tr["logit_lr"], "weight_decay": 0.0}]
    )
    loss_cfg = {
        "duration_weight": tr["duration_weight"],
        "duration_huber_delta": tr["duration_huber_delta"],
    }
    sampler = CharacterSampler(test_ds.splits["train"], seed + 100)
    rng = torch.Generator(device="cuda").manual_seed(seed + 200)

    nchar = tr["transfer_characters_per_batch"]
    nutt = tr["utterances_per_character"]
    target_updates = tr["transfer_updates"]
    eval_every = tr["transfer_eval_every"]
    steps_per_round = math.ceil(len(test_names) / nchar)
    w_c = mcfg["coarse_loss_weight"]
    w_concept = mcfg["transfer_concept_weight"]
    tether_c, tether_f, w_rms = mcfg["rms_tether_coarse"], mcfg["rms_tether_full"], mcfg["rms_tether_weight"]
    strip_cap = bool(tr.get("strip_caption", True))
    anneal_rounds = max(1, int(round(target_updates * mcfg["k_anneal_fraction"])))

    c_targets_gpu = torch.from_numpy(t_targets_np).cuda()
    c_mask_gpu = torch.from_numpy(t_mask_np).cuda()

    best = {"loss": float("inf"), "round": 0, "state": None}
    history = []

    def run_eval(round_idx: int, step_idx: int) -> dict:
        bank.eval()
        with torch.no_grad():
            pc, pf, zf, rc_rms, rf_rms = bank.forward_nested(
                range(len(test_names)), stopgrad_coarse=False, return_raw_rms=True
            )
        m_c = evaluate_bank(
            teacher,
            test_ds,
            pc,
            split="validation",
            eval_batch_size=tr["eval_batch_size"],
            eval_timesteps=tuple(tr["eval_timesteps"]),
            duration_weight=tr["duration_weight"],
            duration_huber_delta=tr["duration_huber_delta"],
            seed=seed + 300,
            strip_caption=strip_cap,
        )
        m_f = evaluate_bank(
            teacher,
            test_ds,
            pf,
            split="validation",
            eval_batch_size=tr["eval_batch_size"],
            eval_timesteps=tuple(tr["eval_timesteps"]),
            duration_weight=tr["duration_weight"],
            duration_huber_delta=tr["duration_huber_delta"],
            seed=seed + 300,
            strip_caption=strip_cap,
        )
        rec = {
            "round": round_idx,
            "step": step_idx,
            "k8_val_fm": m_c["fm_mse"],
            "k32_val_fm": m_f["fm_mse"],
            "k32_val_loss": m_f["loss"],
            "cal_full_rms": round(float(pf.square().mean().sqrt().item()), 4),
            "raw_full_rms": round(float(rf_rms.mean().item()), 4),
        }
        if (round_idx >= anneal_rounds or round_idx == target_updates) and m_f["loss"] < best["loss"]:
            best["loss"] = m_f["loss"]
            best["round"] = round_idx
            best["state"] = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}
        history.append(rec)
        print(
            f"[test116 oracle r={round_idx:3d}] k8 fm={m_c['fm_mse']:.4f} | k32 fm={m_f['fm_mse']:.4f} | "
            f"rms cal={rec['cal_full_rms']:.3f} raw={rec['raw_full_rms']:.3f}",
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
        batch = test_ds.batch(indices, teacher)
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
        )["loss"].view(len(chosen), nutt).mean(1).sum()
        lp_f = speaker_losses(
            teacher, batch, pf.repeat_interleave(nutt, dim=0).to(teacher.dtype), loss_cfg, noise=noise, t=t
        )["loss"].view(len(chosen), nutt).mean(1).sum()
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
    with torch.no_grad():
        pc, pf, zf = bank.forward_nested(range(len(test_names)), stopgrad_coarse=False)
    save_file(
        {
            "oracle_k8": pc.detach().cpu(),
            "oracle_k32": pf.detach().cpu(),
            "z_full": zf.detach().cpu(),
        },
        str(out_ckpt),
    )
    atomic_json(
        ROOT / "oracle_transfer_results.json",
        {
            "elapsed_seconds": round(elapsed, 2),
            "best_round": best["round"],
            "history": history,
        },
    )
    print(f"[test116] Saved {out_ckpt} (best_round={best['round']}, {elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
