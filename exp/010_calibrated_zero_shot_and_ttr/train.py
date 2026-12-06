"""Train calibrated antisymmetric PaletteZeroShotEncoder on frozen exp/008 dictionary + SSD cache."""

from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.stats import pearsonr
from torch import nn
from torch.nn import functional as F

from exp.lib.data import SpeakerDataset, evaluate_bank, load_frozen_teacher, strip_batch_caption
from exp.lib.io import DEFAULT_DATASET_ROOT, atomic_json, read_json, setup_deterministic
from exp.lib.steering_eval import CONCEPT_NAMES
from exp.lib.zero_shot import (
    FrozenPaletteDecoder,
    PackedRefCache,
    PaletteZeroShotEncoder,
    listwise_support_ce,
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
def eval_val116_diagnostics(
    encoder: PaletteZeroShotEncoder,
    decoder: FrozenPaletteDecoder,
    val_cache: PackedRefCache,
    val_tok_f_oracle: torch.Tensor,
) -> dict:
    encoder.eval()
    ref_s, ref_m, a_ref = val_cache.collate_clips(val_cache.primary_clip, device="cuda", augment=False)
    u_m, u_f, _, _, s_bip = encoder(ref_s, ref_m, a_ref, decoder, return_bipolar_s=True)
    tok_c, tok_f, z_f, _, rf_rms = decoder.decode_logits(u_m, u_f, ste=False, return_raw_rms=True)

    tok_mse = float(F.mse_loss(tok_f.float(), val_tok_f_oracle.cuda().float()).item())
    tok_cos = float(F.cosine_similarity(tok_f.flatten(1), val_tok_f_oracle.cuda().flatten(1), dim=-1).mean().item())
    delta_f = torch.einsum("br,trd->btd", z_f[:, 64:] @ decoder.d_fine, decoder.proj).flatten(1)
    delta_f_norm = float(delta_f.norm(dim=-1).mean().item())
    df_u = F.normalize(delta_f, dim=-1)
    df_pair_cos = float((df_u @ df_u.T).mean().item())

    # Measure Top-24 vs Rank-48 logit margin in u_fine
    u_sorted, _ = torch.sort(u_f, dim=-1, descending=True)
    margin_24_48 = float((u_sorted[:, 23] - u_sorted[:, 47]).mean().item())

    z_np = z_f.cpu().numpy()
    a_np = a_ref.cpu().numpy()
    valid = a_np[:, 4] > 0.5
    bipolar_r = {}
    for a_i, cname in enumerate(CONCEPT_NAMES):
        s = z_np[valid, 2 * a_i] - z_np[valid, 2 * a_i + 1]
        y = a_np[valid, a_i]
        r = float(pearsonr(s, y)[0]) if s.std() > 1e-8 else 0.0
        bipolar_r[cname] = round(r, 4)
    mean_bip_r = float(np.mean(list(bipolar_r.values())))
    coact = sum(int(((z_f[:, 2 * p] > 0) & (z_f[:, 2 * p + 1] > 0)).sum().item()) for p in range(4))
    ac_gain = [round(float(x), 3) for x in (0.25 + F.softplus(encoder.ac_theta)).cpu().tolist()]
    tau_val = [round(float(x), 3) for x in F.softplus(encoder.bipolar_eta).cpu().tolist()]
    encoder.train()
    return {
        "val116_tok_mse": round(tok_mse, 5),
        "val116_tok_cos": round(tok_cos, 4),
        "val116_delta_fine_norm": round(delta_f_norm, 2),
        "val116_df_pair_cos": round(df_pair_cos, 4),
        "val116_u_fine_margin_24_48": round(margin_24_48, 4),
        "val116_raw_full_rms": round(float(rf_rms.mean().item()), 4),
        "val116_bipolar_r": bipolar_r,
        "val116_mean_bipolar_r": round(mean_bip_r, 4),
        "opposite_pole_coactivations": coact,
        "ac_gain": ac_gain,
        "bipolar_tau": tau_val,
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
    encoder.eval()
    ref_s, ref_m, a_ref = val_cache.collate_clips(val_cache.primary_clip, device="cuda", augment=False)
    u_m, u_f, _, _ = encoder(ref_s, ref_m, a_ref, decoder)
    _, tok_f, _ = decoder.decode_logits(u_m, u_f, ste=False)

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

    # Load frozen exp/008 canonical dictionary & oracle targets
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
        c_macro_star_928 = z_star_928[:, :64] @ decoder.d_macro
        delta_fine_star_928 = torch.einsum("br,trd->btd", z_star_928[:, 64:] @ decoder.d_fine, decoder.proj).flatten(1)
        tok_c_star_928 = decoder.decode_sparse(
            torch.cat([z_star_928[:, :64], torch.zeros_like(z_star_928[:, 64:])], dim=-1)
        )
        tok_f_star_928 = decoder.decode_sparse(z_star_928)
        s_star_928 = torch.stack([z_star_928[:, 2 * a] - z_star_928[:, 2 * a + 1] for a in range(4)], dim=1)
        val_tok_f_oracle = decoder.decode_sparse(v008["z_full"].cuda().float())

    cache_dir = Path(cfg["ssd_cache_dir"])
    tr_cache = PackedRefCache(cache_dir / "train928_refs.pt")
    val_cache = PackedRefCache(cache_dir / "val116_refs.pt")
    assert len(tr_cache.char_names) == 928 and len(val_cache.char_names) == 116

    band_by_char = {e["character"]: e["f0_band"] for e in cohorts["joint"]}
    bands = [band_by_char[c] for c in tr_cache.char_names]
    b_counts = Counter(bands)
    char_probs = np.array([1.0 / (len(b_counts) * b_counts[b]) for b in bands], dtype=np.float64)
    char_probs /= char_probs.sum()

    encoder = PaletteZeroShotEncoder(**cfg["encoder"]).cuda()
    n_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"Calibrated PaletteZeroShotEncoder initialized: {n_params / 1e6:.2f}M trainable params", flush=True)

    np_rng = np.random.default_rng(cfg["seed"] + 11)
    s1 = cfg["stage1"]

    def delta_and_supp_loss(
        u_m: torch.Tensor,
        u_f: torch.Tensor,
        z_f: torch.Tensor,
        s_bip: torch.Tensor,
        a_ref: torch.Tensor,
        c_t: torch.Tensor,
        *,
        use_support_ce: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1. Fine token-delta direction + RMS-scaled norm loss (NOT raw 6144-D L2 norm!) + Macro code MSE
        df_pred = torch.einsum("br,trd->btd", z_f[:, 64:] @ decoder.d_fine, decoder.proj).flatten(1)
        df_tgt = delta_fine_star_928[c_t]
        df_pred_rms = df_pred.square().mean(dim=-1).add(1e-8).sqrt()
        df_tgt_rms = df_tgt.square().mean(dim=-1).add(1e-8).sqrt()
        l_df = (1.0 - F.cosine_similarity(df_pred, df_tgt, dim=-1)).mean() + 0.5 * F.smooth_l1_loss(
            df_pred_rms, df_tgt_rms, beta=0.05
        )
        l_cm = 0.5 * F.mse_loss(z_f[:, :64] @ decoder.d_macro, c_macro_star_928[c_t])
        l_delta = l_df + l_cm

        # 2. Mildly weighted (4:1 active:inactive) regression ONLY on non-guided Macro (#8..#63) & Fine (#64..#767)
        zf_tgt = z_star_928[c_t, 64:]
        zm_tgt = z_star_928[c_t, 8:64]
        wf = 1.0 + 3.0 * (zf_tgt > 0).float()
        wm = 1.0 + 3.0 * (zm_tgt > 0).float()
        l_z_mild = (F.smooth_l1_loss(F.relu(u_f), zf_tgt, reduction="none", beta=0.1) * wf).mean() + 0.5 * (
            F.smooth_l1_loss(F.relu(u_m[:, 8:]), zm_tgt, reduction="none", beta=0.1) * wm
        ).mean()

        # 3. Listwise support CE on non-guided Macro (#8..#63) & Fine (#64..#767) -> widens rank 24 - rank 48 margin
        if use_support_ce:
            l_supp = listwise_support_ce(
                u_m[:, 8:], zm_tgt, temperature=s1["supp_temp"]
            ) + listwise_support_ce(u_f, zf_tgt, temperature=s1["supp_temp"])
        else:
            l_supp = u_f.new_zeros(())

        # 4. Signed bipolar supervision: 0.7 * clip DSP + 0.3 * static s_star when clip DSP is valid, else s_star
        valid_ac = (a_ref[:, 4:5] > 0.5).float()
        s_clip = 0.5 * a_ref[:, :4]
        s_tgt = valid_ac * (0.7 * s_clip + 0.3 * s_star_928[c_t]) + (1.0 - valid_ac) * s_star_928[c_t]
        l_bip = F.smooth_l1_loss(s_bip, s_tgt, beta=0.2)
        return l_delta, l_z_mild, l_supp, l_bip

    def compute_calibrated_stage1(
        char_ids: np.ndarray,
        clips_a1: list[int],
        clips_a2: list[int] | None,
        *,
        km: int,
        kf: int,
        slope: float,
        enable_mixup: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        c_t = torch.tensor(char_ids, device="cuda", dtype=torch.long)
        rs1, rm1, a1 = tr_cache.collate_clips(
            clips_a1,
            device="cuda",
            augment=True,
            frame_dropout=s1["frame_dropout"],
            acoustic_dropout=s1["acoustic_dropout"],
            state_noise_std=s1["state_noise_std"],
            rng=np_rng,
        )
        u_m1, u_f1, h_m1, h_f1, s_b1 = encoder(rs1, rm1, a1, decoder, return_bipolar_s=True)
        tc1, tf1, zf1, rc_rms1, rf_rms1 = decoder.decode_logits(
            u_m1, u_f1, k_macro=km, k_fine=kf, ste=True, ste_slope=slope, stopgrad_coarse=True, return_raw_rms=True
        )
        l_tok = s1["w_tok_coarse"] * F.mse_loss(tc1, tok_c_star_928[c_t]) + s1["w_tok_full"] * F.mse_loss(
            tf1, tok_f_star_928[c_t]
        )
        l_delta, l_zm, l_supp, l_bip = delta_and_supp_loss(u_m1, u_f1, zf1, s_b1, a1, c_t, use_support_ce=True)
        l_rms = F.relu(rc_rms1 - 0.78).square().mean() + F.relu(rf_rms1 - 0.85).square().mean()
        l_infonce = torch.zeros((), device="cuda")

        if clips_a2 is not None:
            rs2, rm2, a2 = tr_cache.collate_clips(
                clips_a2,
                device="cuda",
                augment=True,
                frame_dropout=s1["frame_dropout"],
                acoustic_dropout=s1["acoustic_dropout"],
                state_noise_std=s1["state_noise_std"],
                rng=np_rng,
            )
            u_m2, u_f2, _, h_f2, s_b2 = encoder(rs2, rm2, a2, decoder, return_bipolar_s=True)
            tc2, tf2, zf2, rc_rms2, rf_rms2 = decoder.decode_logits(
                u_m2, u_f2, k_macro=km, k_fine=kf, ste=True, ste_slope=slope, stopgrad_coarse=True, return_raw_rms=True
            )
            l_tok = 0.5 * (
                l_tok
                + s1["w_tok_coarse"] * F.mse_loss(tc2, tok_c_star_928[c_t])
                + s1["w_tok_full"] * F.mse_loss(tf2, tok_f_star_928[c_t])
            )
            ld2, lzm2, ls2, lb2 = delta_and_supp_loss(u_m2, u_f2, zf2, s_b2, a2, c_t, use_support_ce=True)
            l_delta = 0.5 * (l_delta + ld2)
            l_zm = 0.5 * (l_zm + lzm2)
            l_supp = 0.5 * (l_supp + ls2)
            l_bip = 0.5 * (l_bip + lb2)
            l_rms = 0.5 * (
                l_rms + F.relu(rc_rms2 - 0.78).square().mean() + F.relu(rf_rms2 - 0.85).square().mean()
            )
            # Symmetric cross-utterance InfoNCE prevents speaker Fine collapse while enforcing clip invariance!
            sim = (F.normalize(h_f1, dim=-1) @ F.normalize(h_f2, dim=-1).T) / 0.10
            labels = torch.arange(len(char_ids), device="cuda")
            l_infonce = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))

        # Representation Mixup (prevents memorizing the 928 training speakers)
        l_mix = torch.zeros((), device="cuda")
        if enable_mixup and s1["mixup_prob"] > 0.0 and np_rng.random() < s1["mixup_prob"]:
            bsz = len(char_ids)
            perm = torch.randperm(bsz, device="cuda")
            lam_val = float(np_rng.beta(s1["mixup_alpha"], s1["mixup_alpha"]))
            hm_mix = lam_val * h_m1 + (1.0 - lam_val) * h_m1[perm]
            hf_mix = lam_val * h_f1 + (1.0 - lam_val) * h_f1[perm]
            sb_mix = lam_val * s_b1 + (1.0 - lam_val) * s_b1[perm]
            um_mix, uf_mix = encoder.logits_from_latents(hm_mix, hf_mix, sb_mix, decoder)
            tc_mix, tf_mix, zf_mix = decoder.decode_logits(
                um_mix, uf_mix, k_macro=km, k_fine=kf, ste=True, ste_slope=slope, stopgrad_coarse=True
            )
            tok_f_mix_tgt = lam_val * tok_f_star_928[c_t] + (1.0 - lam_val) * tok_f_star_928[c_t[perm]]
            tok_c_mix_tgt = lam_val * tok_c_star_928[c_t] + (1.0 - lam_val) * tok_c_star_928[c_t[perm]]
            df_mix_pred = torch.einsum("br,trd->btd", zf_mix[:, 64:] @ decoder.d_fine, decoder.proj).flatten(1)
            df_mix_tgt = lam_val * delta_fine_star_928[c_t] + (1.0 - lam_val) * delta_fine_star_928[c_t[perm]]
            l_mix = (
                0.5 * F.mse_loss(tc_mix, tok_c_mix_tgt)
                + F.mse_loss(tf_mix, tok_f_mix_tgt)
                + 0.5 * (1.0 - F.cosine_similarity(df_mix_pred, df_mix_tgt, dim=-1)).mean()
            )

        total = (
            l_tok
            + s1["w_delta"] * l_delta
            + s1["w_z_mild"] * l_zm
            + s1["w_supp"] * l_supp
            + s1["w_bipolar"] * l_bip
            + s1["w_infonce"] * l_infonce
            + s1["w_rms"] * l_rms
            + 0.3 * l_mix
        )
        return total, {"tok_c": tc1, "tok_f": tf1}

    # --- STAGE 1: Calibrated Dictionary-Space Warmup (auto-resume if matching stage1 ckpt exists) ---
    s1_ckpt_path = CKPT / "zs_encoder_stage1.safetensors"
    s1_loaded = False
    if s1_ckpt_path.exists():
        try:
            s1_sd = load_file(str(s1_ckpt_path))
            encoder.load_state_dict(s1_sd)
            s1_loaded = True
            s1_elapsed = 0.0
            best_s1 = {"score": 0.0, "step": -1}
            s1_history = [{"resumed_from_stage1_ckpt": True}]
            print("Resumed matching zs_encoder_stage1.safetensors — skipping Stage 1!", flush=True)
        except Exception as exc:
            print(f"Existing stage1 ckpt incompatible ({exc}); training Stage 1 fresh.", flush=True)

    if not s1_loaded:
        print("\n=== STAGE 1: Calibrated Dictionary-Space Warmup ===", flush=True)
        t_s1 = time.perf_counter()
        opt1 = torch.optim.AdamW(encoder.parameters(), lr=s1["lr"], weight_decay=s1["weight_decay"])
        s1_history = []
        best_s1 = {"score": float("inf"), "state": None, "step": 0}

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
            loss, _ = compute_calibrated_stage1(char_ids, clips1, clips2, km=km, kf=kf, slope=slope, enable_mixup=True)
            loss.backward()
            nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            opt1.step()

            if step % s1["eval_every"] == 0 or step == s1["steps"]:
                ev = eval_val116_diagnostics(encoder, decoder, val_cache, val_tok_f_oracle)
                ev["step"] = step
                s1_history.append(ev)
                score = ev["val116_tok_mse"] - 0.05 * ev["val116_mean_bipolar_r"]
                if step >= s1["k_anneal_steps"] and score < best_s1["score"]:
                    best_s1 = {
                        "score": score,
                        "step": step,
                        "state": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
                    }
                print(
                    f"[S1 step={step:4d}] mse={ev['val116_tok_mse']:.4f} cos={ev['val116_tok_cos']:.4f} "
                    f"||df||={ev['val116_delta_fine_norm']:.1f} paircos={ev['val116_df_pair_cos']:.3f} "
                    f"m24-48={ev['val116_u_fine_margin_24_48']:.3f} "
                    f"rms={ev['val116_raw_full_rms']:.3f} bip_r={ev['val116_mean_bipolar_r']:.3f} {ev['val116_bipolar_r']}",
                    flush=True,
                )

        s1_elapsed = time.perf_counter() - t_s1
        encoder.load_state_dict(best_s1["state"])
        save_file({k: v.detach().cpu() for k, v in encoder.state_dict().items()}, str(s1_ckpt_path))
        print(f"Stage 1 done in {s1_elapsed:.1f}s (best step={best_s1['step']})", flush=True)

    # --- STAGE 2: Cross-Utterance Teacher Velocity & Duration Distillation ---
    print("\n=== STAGE 2: Cross-Utterance Teacher Velocity Distillation (3,000 steps) ===", flush=True)
    # Keep dataset RAM caches lean (NVMe SSD handles misses fast; prevents 30Gi host OOM)
    joint_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, tr_cache.char_names, cache_mib=512)
    val_ds = SpeakerDataset(DEFAULT_DATASET_ROOT, val_cache.char_names, cache_mib=128)
    teacher, _ = load_frozen_teacher(joint_ds, precision="bf16", device="cuda")
    val32_indices = [val_cache.char_names.index(c) for c in cohorts["exp007_val32"]]

    s2 = cfg["stage2"]
    opt2 = torch.optim.AdamW(encoder.parameters(), lr=s2["lr"], weight_decay=s2["weight_decay"])
    cuda_rng = torch.Generator(device="cuda").manual_seed(cfg["seed"] + 202)
    s2_history = []

    init_d = eval_val116_diagnostics(encoder, decoder, val_cache, val_tok_f_oracle)
    init_t = eval_val116_tvd_and_fm(encoder, decoder, teacher, val_cache, val_ds, val32_indices, cfg["seed"])
    init_rec = {"step": 0, **init_t, **init_d}
    init_comp = init_rec["val116_tvd_nmse"] - 0.003 * init_rec["val116_mean_bipolar_r"]
    init_rec["composite_score"] = round(init_comp, 5)
    s2_history.append(init_rec)
    print(
        f"[S2 step=   0] tvd={init_rec['val116_tvd_nmse']:.5f} fm32={init_rec['val32_test_fm_mse']:.5f} "
        f"||df||={init_rec['val116_delta_fine_norm']:.1f} m24-48={init_rec['val116_u_fine_margin_24_48']:.3f} "
        f"bip_r={init_rec['val116_mean_bipolar_r']:.3f} comp={init_comp:.5f}",
        flush=True,
    )
    best_s2 = {
        "score": init_comp,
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

        l_s1, aux = compute_calibrated_stage1(
            char_ids, clips_a, clips_a2, km=8, kf=24, slope=s2["ste_slope"], enable_mixup=False
        )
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
            ev_d = eval_val116_diagnostics(encoder, decoder, val_cache, val_tok_f_oracle)
            ev_t = eval_val116_tvd_and_fm(encoder, decoder, teacher, val_cache, val_ds, val32_indices, cfg["seed"])
            rec = {"step": step, **ev_t, **ev_d}
            comp = rec["val116_tvd_nmse"] - 0.003 * rec["val116_mean_bipolar_r"]
            rec["composite_score"] = round(comp, 5)
            s2_history.append(rec)
            if comp < best_s2["score"]:
                best_s2 = {
                    "score": comp,
                    "step": step,
                    "state": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
                }
                save_file(best_s2["state"], str(CKPT / "zs_encoder_best.safetensors"))
            print(
                f"[S2 step={step:4d}] tvd={rec['val116_tvd_nmse']:.5f} fm32={rec['val32_test_fm_mse']:.5f} "
                f"||df||={rec['val116_delta_fine_norm']:.1f} paircos={rec['val116_df_pair_cos']:.3f} "
                f"m24-48={rec['val116_u_fine_margin_24_48']:.3f} "
                f"bip_r={rec['val116_mean_bipolar_r']:.3f} {rec['val116_bipolar_r']} comp={comp:.5f}",
                flush=True,
            )

    s2_elapsed = time.perf_counter() - t_s2
    encoder.load_state_dict(best_s2["state"])
    save_file({k: v.detach().cpu() for k, v in encoder.state_dict().items()}, str(CKPT / "zs_encoder_best.safetensors"))
    print(f"Stage 2 done in {s2_elapsed:.1f}s (best step={best_s2['step']}, comp={best_s2['score']:.5f})", flush=True)

    atomic_json(
        ROOT / "train_results.json",
        {
            "config": cfg,
            "encoder_params": n_params,
            "stage1": {"elapsed_seconds": round(s1_elapsed, 1), "best_step": best_s1["step"], "history": s1_history},
            "stage2": {"elapsed_seconds": round(s2_elapsed, 1), "best_step": best_s2["step"], "history": s2_history},
        },
    )
    print("Saved exp/010 train_results.json", flush=True)


if __name__ == "__main__":
    main()
