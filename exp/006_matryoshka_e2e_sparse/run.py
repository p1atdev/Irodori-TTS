"""Train and evaluate Matryoshka E2E Sparse Dictionary (64 Macro k=8 + 448 Fine k=24) on 160 F0-balanced chars."""

from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file
from scipy.stats import pearsonr, spearmanr
from torch import nn

from exp.lib.data import (
    CharacterSampler,
    SpeakerDataset,
    evaluate_bank,
    load_frozen_codec,
    load_frozen_teacher,
    speaker_losses,
)
from exp.lib.f0_cohort import F0_BANDS, select_f0_balanced_cohort
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, read_jsonl, setup_deterministic
from exp.lib.sparse import MatryoshkaSparseDictionaryBank
from exp.lib.synthesis import acoustic_summary, save_wav, synthesize_from_tokens

ROOT = Path(__file__).resolve().parent
EXP003 = ROOT.parent / "003_e2e_sparse_balanced"
CKPT = ROOT / "checkpoints"
ARTIFACTS = ROOT / "artifacts"


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\u3040-\u30ff\u4e00-\u9fff]+", "_", name).strip("_")[:60]


def annealed_k(round_idx: int, total_rounds: int, k_start: int, k_target: int, frac: float) -> int:
    anneal_rounds = max(1, int(round(total_rounds * frac)))
    if round_idx >= anneal_rounds:
        return k_target
    progress = round_idx / anneal_rounds
    val = k_target + 0.5 * (k_start - k_target) * (1.0 + math.cos(math.pi * progress))
    return max(k_target, int(round(val)))


def train_matryoshka(phase: str, cfg: dict, dataset: SpeakerDataset, teacher, bank: MatryoshkaSparseDictionaryBank) -> dict:
    tr = cfg["training"]
    mcfg = cfg["model"]
    nchar = tr["characters_per_batch"]
    nutt = tr["utterances_per_character"]
    target_updates = tr[f"{phase}_updates"]
    eval_every = tr[f"{phase}_eval_every"]
    assert len(dataset.names) % nchar == 0
    steps_per_round = len(dataset.names) // nchar

    params = [{"params": bank.logits.parameters(), "lr": tr["logit_lr"]}]
    if phase == "joint":
        params.append({"params": [bank.dictionary, bank.proj], "lr": tr["dict_lr"]})

    opt = torch.optim.AdamW(params, weight_decay=tr["weight_decay"])
    sampler = CharacterSampler(dataset.splits["train"], cfg["seed"] + (0 if phase == "joint" else 100))
    rng = torch.Generator(device="cuda").manual_seed(cfg["seed"] + (1 if phase == "joint" else 101))
    loss_cfg = {
        "duration_weight": tr["duration_weight"],
        "duration_huber_delta": tr["duration_huber_delta"],
    }
    w_coarse = float(mcfg["coarse_loss_weight"])
    anneal_rounds = max(1, int(round(target_updates * mcfg["k_anneal_fraction"])))

    best = {"loss": float("inf"), "round": 0, "state": None}
    history = []

    def run_eval(round_idx: int, step_idx: int) -> dict:
        bank.eval()
        with torch.no_grad():
            t_c, t_f = bank.forward_nested(range(len(dataset.names)))
            z_c, z_f = bank.nested_sparse_codes(range(len(dataset.names)), ste=False)
        m_c = evaluate_bank(
            teacher,
            dataset,
            t_c,
            split="validation",
            eval_batch_size=tr["eval_batch_size"],
            eval_timesteps=tuple(tr["eval_timesteps"]),
            duration_weight=tr["duration_weight"],
            duration_huber_delta=tr["duration_huber_delta"],
            seed=cfg["seed"],
        )
        m_f = evaluate_bank(
            teacher,
            dataset,
            t_f,
            split="validation",
            eval_batch_size=tr["eval_batch_size"],
            eval_timesteps=tuple(tr["eval_timesteps"]),
            duration_weight=tr["duration_weight"],
            duration_huber_delta=tr["duration_huber_delta"],
            seed=cfg["seed"],
        )
        macro_active = int((z_c[:, : mcfg["macro_features"]] > 0).any(dim=0).sum().item())
        fine_active = int((z_f[:, mcfg["macro_features"] :] > 0).any(dim=0).sum().item())
        rec = {
            "phase": phase,
            "round": round_idx,
            "step": step_idx,
            "coarse_k8_val": m_c,
            "full_k32_val": m_f,
            "macro_active": macro_active,
            "fine_active": fine_active,
        }
        if (round_idx >= anneal_rounds or round_idx == target_updates) and m_f["loss"] < best["loss"]:
            best["loss"] = m_f["loss"]
            best["round"] = round_idx
            best["state"] = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}
        history.append(rec)
        print(
            f"[{phase} r={round_idx:3d}] coarse_k8 fm={m_c['fm_mse']:.4f} | full_k32 fm={m_f['fm_mse']:.4f} "
            f"(macro={macro_active}/{mcfg['macro_features']}, fine={fine_active}/{mcfg['features']-mcfg['macro_features']})",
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

        chosen, indices, _ = sampler.next(nchar, nutt, target_updates)
        batch = dataset.batch(indices, teacher)
        shape = batch["x0"].shape
        noise = torch.randn(shape, device="cuda", generator=rng)
        t = torch.randn(shape[0], device="cuda", generator=rng).sigmoid().clamp(0.001, 0.999)

        opt.zero_grad(set_to_none=True)
        tok_c, tok_f = bank.forward_nested(chosen, k_macro_override=km, k_fine_override=kf)
        loss_c = speaker_losses(
            teacher, batch, tok_c.repeat_interleave(nutt, dim=0).to(teacher.dtype), loss_cfg, noise=noise, t=t
        )["loss"].view(nchar, nutt).mean(1).sum()
        loss_f = speaker_losses(
            teacher, batch, tok_f.repeat_interleave(nutt, dim=0).to(teacher.dtype), loss_cfg, noise=noise, t=t
        )["loss"].view(nchar, nutt).mean(1).sum()
        total_loss = w_coarse * loss_c + (1.0 - w_coarse) * loss_f
        total_loss.backward()

        for j in chosen:
            nn.utils.clip_grad_norm_([bank.logits[j]], tr["gradient_clip"], error_if_nonfinite=True)
        if phase == "joint":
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
    return {"phase": phase, "elapsed_seconds": round(elapsed, 2), "best_round": best["round"], "history": history}


def _char_acoustics(args: tuple[str, list[str], str]) -> tuple[str, dict[str, float]]:
    char, rels, ds_root = args
    root = Path(ds_root)
    f0s, centroids = [], []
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
        centroids.append(float(np.median(librosa.feature.spectral_centroid(y=mono, sr=sr))))
    return char, {
        "log_f0": float(np.log2(np.median(f0s))) if f0s else float("nan"),
        "centroid_hz": float(np.median(centroids)),
    }


def main() -> None:
    cfg = read_json(ROOT / "config.json")
    setup_deterministic(cfg["seed"])
    CKPT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    f0_map = read_json(EXP003 / "artifacts/f0_catalog.json")
    cohorts003 = read_json(EXP003 / "cohorts.json")

    joint_names = select_f0_balanced_cohort(
        f0_map, sae_split="train", per_band=cfg["cohort"]["joint_per_band"], salt=cfg["cohort"]["salt"]
    )
    transfer_entries = cohorts003["transfer"]
    transfer_names = [e["character"] for e in transfer_entries]
    assert set(joint_names).isdisjoint(transfer_names)

    atomic_json(
        ROOT / "cohorts.json",
        {
            "bands": [name for name, _, _ in F0_BANDS],
            "joint": [{"character": c, **f0_map[c]} for c in joint_names],
            "transfer": transfer_entries,
        },
    )
    print(f"Matryoshka 006: {len(joint_names)} F0-balanced joint chars, {len(transfer_names)} unseen transfer chars (same as 003).", flush=True)

    joint_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, joint_names, cache_mib=cfg["training"]["tensor_cache_mib"])
    transfer_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, transfer_names, cache_mib=cfg["training"]["tensor_cache_mib"])
    teacher, tokenizer = load_frozen_teacher(joint_ds, precision=cfg["training"]["precision"], device="cuda")

    mcfg = cfg["model"]
    bank_joint = MatryoshkaSparseDictionaryBank(
        len(joint_names),
        tokens=mcfg["tokens"],
        features=mcfg["features"],
        macro_features=mcfg["macro_features"],
        k_macro=mcfg["k_macro"],
        k_fine=mcfg["k_fine"],
        speaker_dim=mcfg["speaker_dim"],
        bottleneck_dim=mcfg["code_dim"],
        init_mode="zero",
        use_bias=mcfg["use_bias"],
        ste_negative_slope=1.0,
        seed=cfg["seed"],
    ).cuda()

    joint_log = train_matryoshka("joint", cfg, joint_ds, teacher, bank_joint)
    z_jc, z_jf = bank_joint.nested_sparse_codes(ste=False)
    save_file(
        {
            "logits": torch.stack(list(bank_joint.logits)).detach().cpu(),
            "z_coarse": z_jc.detach().cpu(),
            "z_full": z_jf.detach().cpu(),
            "dictionary": bank_joint.dictionary.detach().cpu(),
            "proj": bank_joint.proj.detach().cpu(),
        },
        str(CKPT / "joint_matryoshka.safetensors"),
    )

    bank_transfer = MatryoshkaSparseDictionaryBank(
        len(transfer_names),
        tokens=mcfg["tokens"],
        features=mcfg["features"],
        macro_features=mcfg["macro_features"],
        k_macro=mcfg["k_macro"],
        k_fine=mcfg["k_fine"],
        speaker_dim=mcfg["speaker_dim"],
        bottleneck_dim=mcfg["code_dim"],
        init_mode="zero",
        use_bias=mcfg["use_bias"],
        ste_negative_slope=1.0,
        seed=cfg["seed"] + 50,
        frozen_dict=bank_joint.dictionary.detach(),
        frozen_proj=bank_joint.proj.detach(),
    ).cuda()

    transfer_log = train_matryoshka("transfer", cfg, transfer_ds, teacher, bank_transfer)
    with torch.no_grad():
        t_c, t_f = bank_transfer.forward_nested(range(len(transfer_names)))
        z_tc, z_tf = bank_transfer.nested_sparse_codes(ste=False)
    save_file(
        {
            "logits": torch.stack(list(bank_transfer.logits)).detach().cpu(),
            "z_coarse": z_tc.detach().cpu(),
            "z_full": z_tf.detach().cpu(),
            "dictionary": bank_transfer.dictionary.detach().cpu(),
            "proj": bank_transfer.proj.detach().cpu(),
        },
        str(CKPT / "transfer_matryoshka.safetensors"),
    )

    tr = cfg["training"]
    cond_tokens = {"matryoshka_coarse_k8": t_c, "matryoshka_full_k32": t_f}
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
            seed=cfg["seed"] + 999,
        )
        print(
            f"[TEST 16 unseen] {name:24s}: fm_mse={test_eval[name]['fm_mse']:.4f}, dur_mae={test_eval[name]['duration_frames_mae']:.2f}",
            flush=True,
        )

    # Synthesize all 16 unseen transfer characters for both coarse_k8 and full_k32
    codec = load_frozen_codec(transfer_ds, device="cuda")
    manifest_rows = read_jsonl(DEFAULT_DATASET_ROOT / "manifest.jsonl")
    by_char_test = {c: [] for c in transfer_names}
    for row in manifest_rows:
        if row["character_group"] in by_char_test and row["utterance_split"] == "test":
            by_char_test[row["character_group"]].append(row)

    syn_cfg = cfg["synthesis"]
    cases = []
    agg_f0 = {k: [] for k in cond_tokens}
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

        fixed_frames = None
        cond_rep = {}
        for cond in ("matryoshka_full_k32", "matryoshka_coarse_k8"):
            wav, sr, frames = synthesize_from_tokens(
                teacher,
                tokenizer,
                codec,
                cond_tokens[cond][idx],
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
            cond_rep[cond] = {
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
                "conditions": cond_rep,
            }
        )
        print(
            f"[SYN {slug:44s}] gt={entry['f0_median_hz']:5.1f} | k8={cond_rep['matryoshka_coarse_k8']['acoustics']['f0_median_hz']} | "
            f"k32={cond_rep['matryoshka_full_k32']['acoustics']['f0_median_hz']}",
            flush=True,
        )

    # Probe the 64-feature Macro Palette on the 160 joint characters!
    by_char_tr: dict[str, list[dict]] = defaultdict(list)
    jset = set(joint_names)
    for row in manifest_rows:
        if row["character_group"] in jset and row["utterance_split"] == "train":
            by_char_tr[row["character_group"]].append(row)
    tasks = [
        (c, [r["audio_path"] for r in sorted(by_char_tr[c], key=lambda x: abs(x["duration_seconds"] - 5.0))[:2]], str(DEFAULT_DATASET_ROOT))
        for c in joint_names
    ]
    ac_joint = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for char, metrics in pool.map(_char_acoustics, tasks, chunksize=8):
            ac_joint[char] = metrics

    Z_macro = z_jc[:, : mcfg["macro_features"]].detach().cpu().numpy()
    Z_fine = z_jf[:, mcfg["macro_features"] :].detach().cpu().numpy()
    macro_probe = {}
    for attr in ("log_f0", "centroid_hz"):
        y = np.array([ac_joint[c][attr] for c in joint_names], dtype=np.float64)
        valid = np.isfinite(y)
        def top_corr(mat, offset):
            out = []
            for j in range(mat.shape[1]):
                if (mat[:, j] > 0).sum() < 8 or mat[:, j].std() < 1e-8:
                    continue
                r, _ = pearsonr(mat[valid, j], y[valid])
                if np.isfinite(r):
                    out.append({"feature": int(j + offset), "pearson_r": round(float(r), 4), "active_chars": int((mat[:, j] > 0).sum())})
            out.sort(key=lambda e: abs(e["pearson_r"]), reverse=True)
            return out[:5]
        macro_probe[attr] = {
            "macro_top5": top_corr(Z_macro, 0),
            "fine_top5": top_corr(Z_fine, mcfg["macro_features"]),
        }
    print("\n=== MATRYOSHKA MACRO (0..63) vs FINE (64..511) ACOUSTIC PROBING ===", flush=True)
    for attr, info in macro_probe.items():
        m_max = max((abs(e["pearson_r"]) for e in info["macro_top5"]), default=0.0)
        f_max = max((abs(e["pearson_r"]) for e in info["fine_top5"]), default=0.0)
        print(f"  {attr:12s}: macro_max|r|={m_max:.3f} (top={info['macro_top5'][:2]}) | fine_max|r|={f_max:.3f}", flush=True)

    syn_summary = {
        "mean_scores": {
            c: {
                "mean_f0_err_semitones": round(float(np.mean(agg_f0[c])), 3),
                "median_f0_err_semitones": round(float(np.median(agg_f0[c])), 3),
            }
            for c in ("matryoshka_full_k32", "matryoshka_coarse_k8")
        },
        "cases": cases,
    }
    atomic_json(ROOT / "synthesis_eval.json", syn_summary)
    atomic_json(
        ROOT / "results.json",
        {
            "config": cfg,
            "joint_training": joint_log,
            "transfer_training": transfer_log,
            "heldout_test_metrics_transfer": test_eval,
            "synthesis_f0_summary": syn_summary["mean_scores"],
            "macro_vs_fine_probing": macro_probe,
        },
    )
    print("\nSaved exp/006 results!", flush=True)


if __name__ == "__main__":
    main()
