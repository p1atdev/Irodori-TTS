"""Train PaletteZeroShotEncoder on frozen exp/008 928-char dictionary (Stage 1 + Stage 2 Cross-Utterance TVD)."""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.stats import pearsonr
from torch import nn
from torch.nn import functional as F

from exp.lib.data import SpeakerDataset, evaluate_bank, load_frozen_teacher, strip_batch_caption
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, setup_deterministic
from exp.lib.sparse import concept_pair_alignment_loss
from exp.lib.steering_eval import CONCEPT_NAMES
from exp.lib.zero_shot import (
    FrozenPaletteDecoder,
    PackedRefCache,
    PaletteZeroShotEncoder,
    balanced_sparse_logit_loss,
)
from irodori_tts.palette_runtime import duration_log_frames, velocity
from irodori_tts.palette_training import masked_mse

ROOT = Path(__file__).resolve().parent
EXP008 = ROOT.parent / "008_fullscale_disentangled_dictionary"
CKPT = ROOT / "checkpoints"
ARTIFACTS = ROOT / "artifacts"


def cosine_lr(step: int, total: int, lr_max: float, lr_min: float) -> float:
    p = min(1.0, max(0.0, step / max(total, 1)))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * p))


def annealed_int(step: int, anneal_steps: int, start: int, target: int) -> int:
    if step >= anneal_steps:
        return target
    p = step / max(anneal_steps, 1)
    return max(target, int(round(target + 0.5 * (start - target) * (1.0 + math.cos(math.pi * p)))))


@torch.no_grad()
def eval_val116_stage1(
    encoder: PaletteZeroShotEncoder,
    decoder: FrozenPaletteDecoder,
    val_cache: PackedRefCache,
    val_tok_f_oracle: torch.Tensor,
    val_z_oracle: torch.Tensor,
) -> dict:
    encoder.eval()
    ref_s, ref_m, a_ref = val_cache.collate_clips(val_cache.primary_clip, device="cuda", augment=False)
    u_m, u_f, _, _ = encoder(ref_s, ref_m, a_ref, decoder)
    tok_c, tok_f, z_f, _, rf_rms = decoder.decode_logits(u_m, u_f, ste=False, return_raw_rms=True)

    tok_mse = float(F.mse_loss(tok_f.float(), val_tok_f_oracle.cuda().float()).item())
    tok_cos = float(F.cosine_similarity(tok_f.flatten(1), val_tok_f_oracle.cuda().flatten(1), dim=-1).mean().item())
    # Bipolar probing on 1-clip inferred z_f vs 1-clip a_ref[:, :4]
    z_np = z_f.cpu().numpy()
    a_np = a_ref.cpu().numpy()
    valid = a_np[:, 4] > 0.5
    bipolar_r = {}
    for a_i, cname in enumerate(CONCEPT_NAMES):
        s = z_np[valid, 2 * a_i] - z_np[valid, 2 * a_i + 1]
        y = a_np[valid, a_i]
        r = float(pearsonr(s, y)[0]) if s.std() > 1e-8 else 0.0
        bipolar_r[cname] = round(r, 4)

    coact = sum(int(((z_f[:, 2 * p] > 0) & (z_f[:, 2 * p + 1] > 0)).sum().item()) for p in range(4))
    encoder.train()
    return {
        "val116_tok_mse_to_oracle": round(tok_mse, 5),
        "val116_tok_cos_to_oracle": round(tok_cos, 4),
        "val116_raw_full_rms": round(float(rf_rms.mean().item()), 4),
        "val116_bipolar_r": bipolar_r,
        "opposite_pole_coactivations": coact,
        "tok_f": tok_f.detach(),
        "tok_c": tok_c.detach(),
    }


@torch.no_grad()
def eval_val116_tvd_and_fm(
    encoder: PaletteZeroShotEncoder,
    decoder: FrozenPaletteDecoder,
    teacher,
    val_cache: PackedRefCache,
    val_ds: SpeakerDataset,
    val32_indices: list[int],
    seed: int,
) -> dict:
    """Evaluate 1-clip zero-shot cross-utterance Velocity NMSE (all 116) + Held-out Test FM (val32)."""
    encoder.eval()
    ref_s, ref_m, a_ref = val_cache.collate_clips(val_cache.primary_clip, device="cuda", augment=False)
    u_m, u_f, _, _ = encoder(ref_s, ref_m, a_ref, decoder)
    tok_c, tok_f, z_f = decoder.decode_logits(u_m, u_f, ste=False)

    # 1. Cross-utterance Velocity NMSE on held-out validation utterance of all 116 chars (B=16 chunks)
    rng = torch.Generator(device="cuda").manual_seed(seed + 777)
    num_v, den_v = 0.0, 0.0
    n_val = len(val_cache.char_names)
    for start in range(0, n_val, 16):
        end = min(n_val, start + 16)
        bsz = end - start
        target_rows = [val_ds.splits["validation"][i][0] for i in range(start, end)]
        batch = strip_batch_caption(val_ds.batch(target_rows, teacher))
        x0 = batch["x0"].to(teacher.dtype)
        t = torch.full((bsz,), 0.45, device="cuda", dtype=torch.float32)
        noise = torch.randn(x0.shape, device="cuda", dtype=teacher.dtype, generator=rng)
        xt = ((1.0 - t[:, None, None]) * x0.float() + t[:, None, None] * noise.float()).to(teacher.dtype)
        xt = xt.masked_fill(~batch["x0_mask"][..., None], 0)

        rs_b, rm_b = ref_s[start:end].to(teacher.dtype), ref_m[start:end]
        v_teach = velocity(teacher, xt, t, batch["text"], batch["text_mask"], rs_b, rm_b, batch["x0_mask"])
        spk_m = torch.ones((bsz, decoder.tokens), device="cuda", dtype=torch.bool)
        v_pred = velocity(
            teacher, xt, t, batch["text"], batch["text_mask"], tok_f[start:end].to(teacher.dtype), spk_m, batch["x0_mask"]
        )
        num_v += float(masked_mse(v_pred, v_teach, batch["x0_mask"]).item()) * bsz
        den_v += float(masked_mse(v_teach, torch.zeros_like(v_teach), batch["x0_mask"]).item()) * bsz
    tvd_nmse = num_v / max(den_v, 1e-8)

    # 2. Held-out test FM MSE on val32 monitor subset (exact match to 007/008)
    fm_32 = evaluate_bank(
        teacher,
        val_ds,
        tok_f,
        split="test",
        eval_batch_size=8,
        eval_timesteps=(0.15, 0.35, 0.65, 0.85),
        duration_weight=0.1,
        duration_huber_delta=0.1,
        seed=seed + 999,
        strip_caption=True,
        char_indices=val32_indices,
    )
    encoder.train()
    return {
        "val116_tvd_nmse": round(tvd_nmse, 5),
        "val32_test_fm_mse": round(fm_32["fm_mse"], 5),
        "val32_test_dur_mae": round(fm_32["duration_frames_mae"], 2),
    }


def main() -> None:
    cfg = read_json(ROOT / "config.json")
    cohorts = read_json(EXP008 / "cohorts.json")
    setup_deterministic(cfg["seed"])
    CKPT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    # Load frozen canonical exp/008 dictionary + oracle codes
    j008 = load_file(str(EXP008 / "checkpoints/joint_fullscale.safetensors"))
    v008 = load_file(str(EXP008 / "checkpoints/val116_transfer.safetensors"))
    decoder = FrozenPaletteDecoder(
        dictionary=j008["dictionary"],
        proj=j008["proj"],
        effective_bias=j008["effective_bias"],
        macro_features=64,
        k_macro=8,
        k_fine=24,
        num_bipolar_pairs=4,
        target_rms=0.75,
        rms_headroom=0.25,
    ).cuda().eval()

    z_star_928 = j008["z_full"].cuda().float()
    with torch.no_grad():
        tok_c_star_928 = decoder.decode_sparse(
            torch.cat([z_star_928[:, :64], torch.zeros_like(z_star_928[:, 64:])], dim=-1)
        )
        tok_f_star_928 = decoder.decode_sparse(z_star_928)
        s_star_928 = torch.stack([z_star_928[:, 2 * a] - z_star_928[:, 2 * a + 1] for a in range(4)], dim=1)
        val_z_oracle = v008["z_full"].cuda().float()
        val_tok_f_oracle = decoder.decode_sparse(val_z_oracle)

    # Load SSD reference caches
    cache_dir = Path(cfg["ssd_cache_dir"])
    tr_cache = PackedRefCache(cache_dir / "train928_refs.pt")
    val_cache = PackedRefCache(cache_dir / "val116_refs.pt")
    assert len(tr_cache.char_names) == 928 and len(val_cache.char_names) == 116

    # Band-balanced sampling probabilities over 928 training characters
    band_by_char = {e["character"]: e["f0_band"] for e in cohorts["joint"]}
    bands = [band_by_char[c] for c in tr_cache.char_names]
    b_counts = Counter(bands)
    char_probs = np.array([1.0 / (len(b_counts) * b_counts[b]) for b in bands], dtype=np.float64)
    char_probs /= char_probs.sum()

    enc_cfg = cfg["encoder"]
    encoder = PaletteZeroShotEncoder(**enc_cfg).cuda()
    n_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"PaletteZeroShotEncoder initialized: {n_params / 1e6:.2f}M trainable params", flush=True)

    np_rng = np.random.default_rng(cfg["seed"] + 11)
    s1 = cfg["stage1"]

    def compute_stage1_losses(
        char_ids: np.ndarray,
        clips_a1: list[int],
        clips_a2: list[int] | None,
        *,
        km: int,
        kf: int,
        slope: float,
    ) -> tuple[torch.Tensor, dict]:
        c_t = torch.tensor(char_ids, device="cuda", dtype=torch.long)
        rs1, rm1, a1 = tr_cache.collate_clips(
            clips_a1,
            device="cuda",
            augment=True,
            frame_dropout=s1["frame_dropout"],
            acoustic_dropout=s1["acoustic_dropout"],
            rng=np_rng,
        )
        u_m1, u_f1, _, h_f1 = encoder(rs1, rm1, a1, decoder)
        tc1, tf1, zf1, rc_rms1, rf_rms1 = decoder.decode_logits(
            u_m1, u_f1, k_macro=km, k_fine=kf, ste=True, ste_slope=slope, stopgrad_coarse=True, return_raw_rms=True
        )
        l_tok = s1["w_tok_coarse"] * F.mse_loss(tc1, tok_c_star_928[c_t]) + s1["w_tok_full"] * F.mse_loss(
            tf1, tok_f_star_928[c_t]
        )
        l_z = balanced_sparse_logit_loss(u_m1, u_f1, z_star_928[c_t], macro_features=64).mean()
        s_hat1 = torch.stack([zf1[:, 2 * a] - zf1[:, 2 * a + 1] for a in range(4)], dim=1)
        l_bip = F.smooth_l1_loss(s_hat1, s_star_928[c_t], beta=0.25) + 0.5 * concept_pair_alignment_loss(
            zf1[:, :64], a1[:, :4], (a1[:, 4:5] > 0.5).expand(-1, 4)
        )
        l_rms = F.relu(rc_rms1 - 0.78).square().mean() + F.relu(rf_rms1 - 0.85).square().mean()
        l_cons = torch.zeros((), device="cuda")

        if clips_a2 is not None:
            rs2, rm2, a2 = tr_cache.collate_clips(
                clips_a2,
                device="cuda",
                augment=True,
                frame_dropout=s1["frame_dropout"],
                acoustic_dropout=s1["acoustic_dropout"],
                rng=np_rng,
            )
            u_m2, u_f2, _, h_f2 = encoder(rs2, rm2, a2, decoder)
            tc2, tf2, zf2, rc_rms2, rf_rms2 = decoder.decode_logits(
                u_m2, u_f2, k_macro=km, k_fine=kf, ste=True, ste_slope=slope, stopgrad_coarse=True, return_raw_rms=True
            )
            l_tok = 0.5 * (
                l_tok
                + s1["w_tok_coarse"] * F.mse_loss(tc2, tok_c_star_928[c_t])
                + s1["w_tok_full"] * F.mse_loss(tf2, tok_f_star_928[c_t])
            )
            l_z = 0.5 * (l_z + balanced_sparse_logit_loss(u_m2, u_f2, z_star_928[c_t], macro_features=64).mean())
            l_rms = 0.5 * (
                l_rms + F.relu(rc_rms2 - 0.78).square().mean() + F.relu(rf_rms2 - 0.85).square().mean()
            )
            l_cons = F.mse_loss(F.normalize(h_f1, dim=-1), F.normalize(h_f2, dim=-1))

        total = l_tok + s1["w_z_bal"] * l_z + s1["w_bipolar"] * l_bip + s1["w_consist"] * l_cons + s1["w_rms"] * l_rms
        return total, {
            "tok_c": tc1,
            "tok_f": tf1,
            "ref_s": rs1,
            "ref_m": rm1,
            "l_tok": float(l_tok.detach().item()),
            "l_z": float(l_z.detach().item()),
            "l_cons": float(l_cons.detach().item()),
        }

    # --- STAGE 1: Dictionary-Space Warmup (fast, no DiT calls) ---
    print("\n=== STAGE 1: Dictionary-Space Warmup ===", flush=True)
    t_s1 = time.perf_counter()
    opt1 = torch.optim.AdamW(encoder.parameters(), lr=s1["lr"], weight_decay=s1["weight_decay"])
    s1_history = []
    best_s1 = {"mse": float("inf"), "state": None, "step": 0}

    for step in range(1, s1["steps"] + 1):
        lr_now = cosine_lr(step - 1, s1["steps"], s1["lr"], s1["min_lr"])
        for pg in opt1.param_groups:
            pg["lr"] = lr_now
        km = annealed_int(step - 1, s1["k_anneal_steps"], s1["k_macro_start"], 8)
        kf = annealed_int(step - 1, s1["k_anneal_steps"], s1["k_fine_start"], 24)
        slope = 1.0 if step <= s1["k_anneal_steps"] else cosine_lr(
            step - s1["k_anneal_steps"], s1["steps"] - s1["k_anneal_steps"], 1.0, s1["ste_final_slope"]
        )

        char_ids = np_rng.choice(928, size=s1["batch_chars"], replace=False, p=char_probs)
        clips1, clips2 = [], []
        for ci in char_ids:
            pool = tr_cache.clips_by_char[int(ci)]
            a1_i, a2_i = np_rng.choice(pool, size=2, replace=(len(pool) < 2))
            clips1.append(int(a1_i))
            clips2.append(int(a2_i))

        opt1.zero_grad(set_to_none=True)
        loss, _ = compute_stage1_losses(char_ids, clips1, clips2, km=km, kf=kf, slope=slope)
        loss.backward()
        nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt1.step()

        if step % s1["eval_every"] == 0 or step == s1["steps"]:
            ev = eval_val116_stage1(encoder, decoder, val_cache, val_tok_f_oracle, val_z_oracle)
            ev_log = {k: v for k, v in ev.items() if not isinstance(v, torch.Tensor)}
            ev_log["step"] = step
            s1_history.append(ev_log)
            if step >= s1["k_anneal_steps"] and ev_log["val116_tok_mse_to_oracle"] < best_s1["mse"]:
                best_s1 = {
                    "mse": ev_log["val116_tok_mse_to_oracle"],
                    "step": step,
                    "state": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
                }
            print(
                f"[S1 step={step:4d}] val116 tok_mse={ev_log['val116_tok_mse_to_oracle']:.5f} "
                f"cos={ev_log['val116_tok_cos_to_oracle']:.4f} rms={ev_log['val116_raw_full_rms']:.3f} "
                f"bip_r={ev_log['val116_bipolar_r']}",
                flush=True,
            )

    s1_elapsed = time.perf_counter() - t_s1
    encoder.load_state_dict(best_s1["state"])
    save_file({k: v.detach().cpu() for k, v in encoder.state_dict().items()}, str(CKPT / "zs_encoder_stage1.safetensors"))
    print(f"Stage 1 done in {s1_elapsed:.1f}s (best step={best_s1['step']}, mse={best_s1['mse']:.5f})", flush=True)

    # --- STAGE 2: Cross-Utterance Teacher Velocity & Duration Distillation ---
    print("\n=== STAGE 2: Cross-Utterance Teacher Velocity Distillation ===", flush=True)
    joint_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, tr_cache.char_names, cache_mib=4096)
    val_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, val_cache.char_names, cache_mib=1024)
    teacher, _ = load_frozen_teacher(joint_ds, precision="bf16", device="cuda")
    val32_indices = [val_cache.char_names.index(c) for c in cohorts["exp007_val32"]]

    s2 = cfg["stage2"]
    opt2 = torch.optim.AdamW(encoder.parameters(), lr=s2["lr"], weight_decay=s2["weight_decay"])
    cuda_rng = torch.Generator(device="cuda").manual_seed(cfg["seed"] + 202)
    s2_history = []

    init_ev2 = eval_val116_tvd_and_fm(encoder, decoder, teacher, val_cache, val_ds, val32_indices, cfg["seed"])
    init_ev2["step"] = 0
    s2_history.append(init_ev2)
    print(f"[S2 step=   0 (S1 init)] {init_ev2}", flush=True)
    best_s2 = {
        "score": init_ev2["val116_tvd_nmse"],
        "step": 0,
        "state": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
    }

    t_s2 = time.perf_counter()
    encoder.train()
    for step in range(1, s2["steps"] + 1):
        lr_now = cosine_lr(step - 1, s2["steps"], s2["lr"], s2["min_lr"])
        for pg in opt2.param_groups:
            pg["lr"] = lr_now

        char_ids = np_rng.choice(928, size=s2["batch_chars"], replace=False, p=char_probs)
        clips_a, clips_a2, rows_b = [], [], []
        for ci in char_ids:
            pool = tr_cache.clips_by_char[int(ci)]
            a_i, b_i = np_rng.choice(pool, size=2, replace=(len(pool) < 2))
            clips_a.append(int(a_i))
            rows_b.append(int(tr_cache.row_idx[int(b_i)]))
            if len(pool) >= 3:
                cands2 = [k for k in pool if k != int(a_i) and k != int(b_i)]
                clips_a2.append(int(cands2[int(np_rng.integers(len(cands2)))]))
            else:
                clips_a2.append(int(b_i))

        batch_b = strip_batch_caption(joint_ds.batch(rows_b, teacher))
        x0 = batch_b["x0"].to(teacher.dtype)
        bsz = x0.shape[0]
        t = torch.randn(bsz, device="cuda", generator=cuda_rng).sigmoid().clamp(s2["t_min"], s2["t_max"])
        noise = torch.randn(x0.shape, device="cuda", dtype=teacher.dtype, generator=cuda_rng)
        xt = ((1.0 - t[:, None, None]) * x0.float() + t[:, None, None] * noise.float()).to(teacher.dtype)
        xt = xt.masked_fill(~batch_b["x0_mask"][..., None], 0)

        opt2.zero_grad(set_to_none=True)
        # Compute Stage-1 regularization + encoded tokens on clip A (unaugmented reference for teacher target!)
        rs_clean, rm_clean, _ = tr_cache.collate_clips(clips_a, device="cuda", augment=False)
        with torch.no_grad():
            v_teach = velocity(
                teacher,
                xt,
                t,
                batch_b["text"],
                batch_b["text_mask"],
                rs_clean.to(teacher.dtype),
                rm_clean,
                batch_b["x0_mask"],
            )
            d_teach = duration_log_frames(
                teacher,
                batch_b["text"],
                batch_b["text_mask"],
                rs_clean.to(teacher.dtype),
                rm_clean,
                batch_b["duration_features"],
            ).float()

        l_s1, aux = compute_stage1_losses(char_ids, clips_a, clips_a2, km=8, kf=24, slope=s2["ste_slope"])
        tok_f = aux["tok_f"].to(teacher.dtype)
        tok_c = aux["tok_c"].to(teacher.dtype)
        spk_m = torch.ones((bsz, decoder.tokens), device="cuda", dtype=torch.bool)

        v_pred_f = velocity(
            teacher, xt, t, batch_b["text"], batch_b["text_mask"], tok_f, spk_m, batch_b["x0_mask"]
        )
        d_pred_f = duration_log_frames(
            teacher, batch_b["text"], batch_b["text_mask"], tok_f, spk_m, batch_b["duration_features"]
        ).float()

        l_tvd = masked_mse(v_pred_f, v_teach, batch_b["x0_mask"])
        l_fm = masked_mse(v_pred_f, noise.float() - x0.float(), batch_b["x0_mask"])
        l_dur = F.huber_loss(d_pred_f, d_teach, delta=0.1)

        if step % 2 == 0:
            v_pred_c = velocity(
                teacher, xt, t, batch_b["text"], batch_b["text_mask"], tok_c, spk_m, batch_b["x0_mask"]
            )
            l_tvd = l_tvd + 2.0 * s2["coarse_tvd_ratio"] * masked_mse(v_pred_c, v_teach, batch_b["x0_mask"])

        total_loss = s2["w_tvd"] * l_tvd + s2["w_fm"] * l_fm + s2["w_dur"] * l_dur + s2["w_stage1"] * l_s1
        total_loss.backward()
        nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt2.step()

        if step % s2["eval_every"] == 0 or step == s2["steps"]:
            ev2 = eval_val116_tvd_and_fm(encoder, decoder, teacher, val_cache, val_ds, val32_indices, cfg["seed"])
            ev1 = eval_val116_stage1(encoder, decoder, val_cache, val_tok_f_oracle, val_z_oracle)
            ev2["val116_bipolar_r"] = ev1["val116_bipolar_r"]
            ev2["val116_raw_full_rms"] = ev1["val116_raw_full_rms"]
            ev2["step"] = step
            s2_history.append(ev2)
            if ev2["val116_tvd_nmse"] < best_s2["score"]:
                best_s2 = {
                    "score": ev2["val116_tvd_nmse"],
                    "step": step,
                    "state": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
                }
            print(
                f"[S2 step={step:4d}] tvd_nmse={ev2['val116_tvd_nmse']:.5f} "
                f"val32_fm={ev2['val32_test_fm_mse']:.5f} dur={ev2['val32_test_dur_mae']:.2f} "
                f"rms={ev2['val116_raw_full_rms']:.3f} bip_r={ev2['val116_bipolar_r']}",
                flush=True,
            )

    s2_elapsed = time.perf_counter() - t_s2
    encoder.load_state_dict(best_s2["state"])
    save_file({k: v.detach().cpu() for k, v in encoder.state_dict().items()}, str(CKPT / "zs_encoder_best.safetensors"))
    print(f"Stage 2 done in {s2_elapsed:.1f}s (best step={best_s2['step']}, tvd_nmse={best_s2['score']:.5f})", flush=True)

    atomic_json(
        ROOT / "train_results.json",
        {
            "config": cfg,
            "encoder_params": n_params,
            "stage1": {"elapsed_seconds": round(s1_elapsed, 1), "best_step": best_s1["step"], "history": s1_history},
            "stage2": {"elapsed_seconds": round(s2_elapsed, 1), "best_step": best_s2["step"], "history": s2_history},
        },
    )
    print("Saved exp/009 train_results.json", flush=True)


if __name__ == "__main__":
    main()
