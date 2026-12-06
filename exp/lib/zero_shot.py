"""Zero-shot 1-clip sparse speaker encoder and transcript-free Probe-TVD refiner."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from irodori_tts.palette import PerceiverBlock
from irodori_tts.palette_runtime import duration_log_frames, encode_text, velocity

from .sparse import concept_pair_alignment_loss, soft_rms_calibrate, topk_mask, topk_ste

DEFAULT_PROBE_TEXTS = (
    "今日は良い天気ですね、少し歩きましょう。",
    "静かな夜に、遠くで風の音が聞こえます。",
)


class FrozenPaletteDecoder(nn.Module):
    """Frozen wrapper around the canonical exp/008 Disentangled Matryoshka Dictionary."""

    def __init__(
        self,
        *,
        dictionary: torch.Tensor,
        proj: torch.Tensor,
        effective_bias: torch.Tensor,
        macro_features: int = 64,
        k_macro: int = 8,
        k_fine: int = 24,
        num_bipolar_pairs: int = 4,
        target_rms: float = 0.75,
        rms_headroom: float = 0.25,
    ):
        super().__init__()
        self.macro_features = int(macro_features)
        self.features = int(dictionary.shape[0])
        self.fine_features = self.features - self.macro_features
        self.code_dim = int(dictionary.shape[1])
        self.tokens = int(proj.shape[0])
        self.speaker_dim = int(proj.shape[2])
        self.k_macro = int(k_macro)
        self.k_fine = int(k_fine)
        self.num_bipolar_pairs = int(num_bipolar_pairs)
        self.target_rms = float(target_rms)
        self.rms_headroom = float(rms_headroom)

        d_unit = F.normalize(dictionary.detach().float(), dim=1, eps=1e-8)
        self.register_buffer("d_unit", d_unit)
        self.register_buffer("d_macro", d_unit[: self.macro_features].contiguous())
        self.register_buffer("d_fine", d_unit[self.macro_features :].contiguous())
        self.register_buffer("proj", proj.detach().float().contiguous())
        self.register_buffer("effective_bias", effective_bias.detach().float().contiguous())

    def decode_sparse(self, z_full: torch.Tensor) -> torch.Tensor:
        """Decode exact non-negative sparse code `z_full (B, F)` -> calibrated `(B, T, D)`."""
        code = z_full.float() @ self.d_unit
        raw = self.effective_bias[None] + torch.einsum("br,trd->btd", code, self.proj)
        return soft_rms_calibrate(raw, target_rms=self.target_rms, headroom=self.rms_headroom)

    def decode_logits(
        self,
        u_macro: torch.Tensor,
        u_fine: torch.Tensor,
        *,
        k_macro: int | None = None,
        k_fine: int | None = None,
        ste: bool = False,
        ste_slope: float = 1.0,
        stopgrad_coarse: bool = False,
        fixed_macro_mask: torch.Tensor | None = None,
        fixed_fine_mask: torch.Tensor | None = None,
        return_raw_rms: bool = False,
    ):
        """Map `(u_macro, u_fine)` logits through TopK + Pole Winner Gating into calibrated tokens."""
        km = self.k_macro if k_macro is None else int(k_macro)
        kf = self.k_fine if k_fine is None else int(k_fine)

        if fixed_macro_mask is not None:
            z_macro = F.relu(u_macro) * fixed_macro_mask.to(u_macro.dtype)
        elif ste:
            z_macro = topk_ste(u_macro, km, negative_slope=ste_slope, num_bipolar_pairs=self.num_bipolar_pairs)
        else:
            z_macro = topk_mask(u_macro, km, num_bipolar_pairs=self.num_bipolar_pairs)

        if fixed_fine_mask is not None:
            z_fine = F.relu(u_fine) * fixed_fine_mask.to(u_fine.dtype)
        elif ste:
            z_fine = topk_ste(u_fine, kf, negative_slope=ste_slope)
        else:
            z_fine = topk_mask(u_fine, kf)

        delta_macro = torch.einsum("br,trd->btd", z_macro @ self.d_macro, self.proj)
        delta_fine = torch.einsum("br,trd->btd", z_fine @ self.d_fine, self.proj)

        raw_coarse = self.effective_bias[None] + delta_macro
        base_for_fine = raw_coarse.detach() if stopgrad_coarse else raw_coarse
        raw_full = base_for_fine + delta_fine

        tok_coarse = soft_rms_calibrate(raw_coarse, target_rms=self.target_rms, headroom=self.rms_headroom)
        tok_full = soft_rms_calibrate(raw_full, target_rms=self.target_rms, headroom=self.rms_headroom)
        z_full = torch.cat([z_macro, z_fine], dim=-1)
        if return_raw_rms:
            rc_rms = raw_coarse.float().square().mean(dim=-1).add(1e-8).sqrt()
            rf_rms = raw_full.float().square().mean(dim=-1).add(1e-8).sqrt()
            return tok_coarse, tok_full, z_full, rc_rms, rf_rms
        return tok_coarse, tok_full, z_full


def antisymmetric_bipolar_logits(
    s: torch.Tensor, tau: torch.Tensor, *, ste: bool = False
) -> torch.Tensor:
    """Map signed bipolar scalars `s (B, C)` & deadzone `tau` to mutually-exclusive `(B, 2*C)` logits.

    Forward is strictly exact: `u[2a] = relu(s[a] - tau[a])`, `u[2a+1] = relu(-s[a] - tau[a])`.
    At least one pole is guaranteed 0, and neutral values `|s| <= tau` stay at exact (0, 0).
    When `ste=True`, passes gentle gradient inside the deadzone so deadlocked neutral slots can adapt.
    """
    pos_hard = F.relu(s - tau)
    neg_hard = F.relu(-s - tau)
    if ste:
        pos_soft = F.leaky_relu(s - tau, negative_slope=0.1)
        neg_soft = F.leaky_relu(-s - tau, negative_slope=0.1)
        pos = pos_soft + (pos_hard - pos_soft).detach()
        neg = neg_soft + (neg_hard - neg_soft).detach()
    else:
        pos, neg = pos_hard, neg_hard
    return torch.stack([pos, neg], dim=-1).flatten(1)


class PaletteZeroShotEncoder(nn.Module):
    """Lightweight (~2.6M param) dictionary-tied Perceiver encoder: (S_ref, a_ref) -> (u_macro, u_fine)."""

    def __init__(
        self,
        *,
        speaker_dim: int = 768,
        dim: int = 384,
        heads: int = 6,
        depth: int = 2,
        num_macro_queries: int = 4,
        num_fine_queries: int = 8,
        code_dim: int = 256,
        macro_features: int = 64,
        fine_features: int = 704,
        acoustic_dim: int = 5,
        fine_query_proj_dim: int = 64,
        dropout: float = 0.05,
        antisymmetric_bipolar: bool = False,
    ):
        super().__init__()
        self.config = {
            "speaker_dim": speaker_dim,
            "dim": dim,
            "heads": heads,
            "depth": depth,
            "num_macro_queries": num_macro_queries,
            "num_fine_queries": num_fine_queries,
            "code_dim": code_dim,
            "macro_features": macro_features,
            "fine_features": fine_features,
            "acoustic_dim": acoustic_dim,
            "fine_query_proj_dim": fine_query_proj_dim,
            "dropout": dropout,
            "antisymmetric_bipolar": antisymmetric_bipolar,
        }
        self.num_macro_queries = num_macro_queries
        self.num_fine_queries = num_fine_queries
        self.antisymmetric_bipolar = bool(antisymmetric_bipolar)

        self.in_norm = nn.LayerNorm(speaker_dim)
        self.in_proj = nn.Linear(speaker_dim, dim)
        self.summary_proj = nn.Linear(speaker_dim, dim)
        self.queries = nn.Parameter(torch.randn(num_macro_queries + num_fine_queries, dim) * 0.02)
        self.blocks = nn.ModuleList([PerceiverBlock(dim, heads, expansion=2) for _ in range(depth)])
        self.q_norm = nn.LayerNorm(dim)

        self.macro_head = nn.Sequential(
            nn.Linear(dim + acoustic_dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.Linear(dim, code_dim),
        )
        self.fine_token_proj = nn.Linear(dim, fine_query_proj_dim)
        self.fine_head = nn.Sequential(
            nn.Linear(num_fine_queries * fine_query_proj_dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.Linear(dim, code_dim),
        )

        if self.antisymmetric_bipolar:
            # Structurally antisymmetric signed bipolar head with lower-bounded acoustic gain (>= 0.25)
            # and learnable deadzone tau so neutral speakers stay at exact 0 on both poles.
            self.ac_theta = nn.Parameter(torch.full((4,), -1.0))
            self.bipolar_eta = nn.Parameter(torch.full((4,), -2.5))
            self.bipolar_res_head = nn.Sequential(
                nn.Linear(dim + acoustic_dim, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, 4),
            )
            with torch.no_grad():
                self.bipolar_res_head[-1].weight.mul_(0.1)
                self.bipolar_res_head[-1].bias.zero_()
        else:
            # Legacy exp/009 direct acoustic shortcut on guided slots #0..#7
            self.ac_shortcut = nn.Linear(acoustic_dim, 8)
            with torch.no_grad():
                self.ac_shortcut.weight.zero_()
                self.ac_shortcut.bias.zero_()
                for a in range(4):
                    self.ac_shortcut.weight[2 * a, a] = 0.5
                    self.ac_shortcut.weight[2 * a + 1, a] = -0.5

        self.gamma_macro = nn.Parameter(torch.tensor(0.5))
        self.bias_macro = nn.Parameter(torch.zeros(macro_features))
        self.gamma_fine = nn.Parameter(torch.tensor(0.5))
        self.bias_fine = nn.Parameter(torch.zeros(fine_features))

    def logits_from_latents(
        self,
        h_macro: torch.Tensor,
        h_fine: torch.Tensor,
        s_bipolar: torch.Tensor | None,
        decoder: FrozenPaletteDecoder,
        a_ref: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map `(h_macro, h_fine, s_bipolar)` to dictionary-tied `(u_macro, u_fine)` (also supports Mixup)."""
        if self.antisymmetric_bipolar:
            assert s_bipolar is not None
            tau = F.softplus(self.bipolar_eta)[None]
            u_guided = antisymmetric_bipolar_logits(s_bipolar, tau, ste=self.training)
            u_macro_free = F.softplus(self.gamma_macro) * (h_macro @ decoder.d_macro[8:].T) + self.bias_macro[None, 8:]
            u_macro = torch.cat([u_guided, u_macro_free], dim=-1)
        else:
            u_macro = F.softplus(self.gamma_macro) * (h_macro @ decoder.d_macro.T) + self.bias_macro[None]
            if a_ref is not None:
                valid_ac = a_ref.float()[:, 4:5].clamp(0.0, 1.0)
                ac_bias = self.ac_shortcut(a_ref.float()) * valid_ac
                u_macro = torch.cat([u_macro[:, :8] + ac_bias, u_macro[:, 8:]], dim=-1)
        u_fine = F.softplus(self.gamma_fine) * (h_fine @ decoder.d_fine.T) + self.bias_fine[None]
        return u_macro, u_fine

    def forward(
        self,
        ref_state: torch.Tensor,
        ref_mask: torch.Tensor,
        a_ref: torch.Tensor,
        decoder: FrozenPaletteDecoder,
        *,
        return_bipolar_s: bool = False,
    ):
        """Encode variable-length `ref_state (B, S, 768)` + `a_ref (B, 5)` -> `(u_macro, u_fine, h_macro, h_fine)`."""
        s = ref_state.float().masked_fill(~ref_mask[..., None], 0.0)
        ctx = self.in_proj(self.in_norm(s))
        summary = self.summary_proj(s[:, :1])
        q = self.queries[None].expand(s.shape[0], -1, -1) + summary
        for block in self.blocks:
            q = block(q, ctx, ref_mask)
        q = self.q_norm(q)

        q_macro = q[:, : self.num_macro_queries].mean(dim=1)
        q_fine = q[:, self.num_macro_queries :]
        a_f = a_ref.float()

        h_macro = self.macro_head(torch.cat([q_macro, a_f], dim=-1))
        h_fine = self.fine_head(self.fine_token_proj(q_fine).flatten(1))

        s_bip = None
        if self.antisymmetric_bipolar:
            valid_ac = a_f[:, 4:5].clamp(0.0, 1.0)
            ac_gain = (0.25 + F.softplus(self.ac_theta))[None]
            s_bip = ac_gain * a_f[:, :4] * valid_ac + self.bipolar_res_head(torch.cat([q_macro, a_f], dim=-1))

        u_macro, u_fine = self.logits_from_latents(h_macro, h_fine, s_bip, decoder, a_ref=a_f)
        if return_bipolar_s:
            return u_macro, u_fine, h_macro, h_fine, s_bip
        return u_macro, u_fine, h_macro, h_fine


def listwise_support_ce(logits: torch.Tensor, z_target: torch.Tensor, *, temperature: float = 0.15) -> torch.Tensor:
    """Temperature-scaled listwise softmax CE widening active-vs-inactive logit margin without positive bias."""
    z_sum = z_target.sum(dim=-1, keepdim=True)
    has_pos = z_sum.squeeze(-1) > 1e-6
    if not has_pos.any():
        return logits.new_zeros(())
    probs = z_target[has_pos] / z_sum[has_pos].clamp_min(1e-6)
    log_p = F.log_softmax(logits[has_pos] / temperature, dim=-1)
    return -(probs * log_p).sum(dim=-1).mean()


def balanced_sparse_logit_loss(
    u_macro: torch.Tensor,
    u_fine: torch.Tensor,
    z_star: torch.Tensor,
    *,
    macro_features: int = 64,
    beta: float = 0.1,
) -> torch.Tensor:
    """50/50 active-vs-inactive balanced smooth L1 loss on `relu(u)` vs target sparse code `z_star`."""
    pred = F.relu(torch.cat([u_macro, u_fine], dim=-1))
    err = F.smooth_l1_loss(pred, z_star.float(), reduction="none", beta=beta)
    pos_mask = (z_star > 0).float()
    neg_mask = 1.0 - pos_mask
    pos_loss = (err * pos_mask).sum(dim=-1) / pos_mask.sum(dim=-1).clamp_min(1.0)
    neg_loss = (err * neg_mask).sum(dim=-1) / neg_mask.sum(dim=-1).clamp_min(1.0)
    return 0.5 * (pos_loss + neg_loss)


class ProbeTVDRefiner:
    """Transcript-free 1-clip Test-Time Refinement via precomputed on-manifold Probe Teacher Velocity Distillation."""

    def __init__(
        self,
        teacher,
        tokenizer,
        decoder: FrozenPaletteDecoder,
        *,
        probe_texts: tuple[str, ...] = DEFAULT_PROBE_TEXTS,
        rollout_steps: int = 4,
        timesteps: tuple[float, ...] = (0.20, 0.40, 0.65, 0.85),
        seed: int = 12345,
    ):
        self.teacher = teacher
        self.decoder = decoder
        self.rollout_steps = int(rollout_steps)
        self.timesteps = tuple(float(t) for t in timesteps)
        self.seed = int(seed)

        # Pre-encode probe texts once at initialization
        text_states, text_masks, dur_feats = [], [], []
        for txt in probe_texts:
            _, t_mask, t_state, d_feat = encode_text(teacher, tokenizer, txt)
            text_states.append(t_state[0])
            text_masks.append(t_mask[0])
            dur_feats.append(d_feat[0])
        max_len = max(s.shape[0] for s in text_states)
        dim_t = text_states[0].shape[-1]
        self.num_probes = len(probe_texts)
        self.probe_text_state = torch.zeros(
            self.num_probes, max_len, dim_t, device=teacher.device, dtype=teacher.dtype
        )
        self.probe_text_mask = torch.zeros(self.num_probes, max_len, device=teacher.device, dtype=torch.bool)
        for i, (ts, tm) in enumerate(zip(text_states, text_masks)):
            self.probe_text_state[i, : ts.shape[0]] = ts
            self.probe_text_mask[i, : tm.shape[0]] = tm
        self.probe_dur_feats = torch.stack(dur_feats, dim=0)

    def refine(
        self,
        ref_state: torch.Tensor,
        a_ref: torch.Tensor,
        u_macro_0: torch.Tensor,
        u_fine_0: torch.Tensor,
        *,
        steps: int = 20,
        adapt_steps: int = 12,
        lr: float = 0.015,
        bipolar_lr_scale: float = 0.27,
        ste_slope: float = 0.20,
        tether_coarse: float = 0.78,
        tether_full: float = 0.85,
        batch_size: int = 4,
    ) -> dict:
        """Refine `(u_macro_0, u_fine_0)` for a single 1-clip speaker in `< 0.5s` without any transcript."""
        device = self.teacher.device
        dtype = self.teacher.dtype
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_start = time.perf_counter()

        s_ref = ref_state.to(device=device, dtype=dtype)
        if s_ref.ndim == 2:
            s_ref = s_ref.unsqueeze(0)
        s_ref_p = s_ref.expand(self.num_probes, -1, -1)
        s_mask_p = torch.ones(s_ref_p.shape[:2], device=device, dtype=torch.bool)

        # --- Step 0: 4-step on-manifold probe rollout + single batched teacher V_target cache ---
        with torch.no_grad():
            d_target = duration_log_frames(
                self.teacher,
                self.probe_text_state,
                self.probe_text_mask,
                s_ref_p,
                s_mask_p,
                self.probe_dur_feats,
            ).float()
            mean_frames = float(d_target.expm1().mean().item())
            l_frames = int(max(96, min(144, round(mean_frames))))
            l_patch = math.ceil(l_frames / self.teacher.cfg.latent_patch_size)
            lat_dim = self.teacher.cfg.patched_latent_dim
            lat_mask_p = torch.ones(self.num_probes, l_patch, device=device, dtype=torch.bool)

            rng = torch.Generator(device=device).manual_seed(self.seed)
            x = torch.randn((self.num_probes, l_patch, lat_dim), device=device, dtype=dtype, generator=rng)
            ts_roll = torch.linspace(1.0, 0.0, self.rollout_steps + 1, device=device, dtype=torch.float32)
            for s_i in range(self.rollout_steps):
                t_cur = ts_roll[s_i]
                t_nxt = ts_roll[s_i + 1]
                v_cur = velocity(
                    self.teacher,
                    x,
                    torch.full((self.num_probes,), t_cur.item(), device=device, dtype=torch.float32),
                    self.probe_text_state,
                    self.probe_text_mask,
                    s_ref_p,
                    s_mask_p,
                    lat_mask_p,
                )
                x = (x.float() + v_cur.float() * (t_nxt - t_cur)).to(dtype)
            x0_hat = x.float()  # (M, L_patch, D_lat)

            # Build all M * K stratified noisy states and compute V_target in ONE teacher pass
            k_t = len(self.timesteps)
            total_states = self.num_probes * k_t
            p_idx = torch.arange(self.num_probes, device=device).repeat_interleave(k_t)
            t_vec = torch.tensor(self.timesteps, device=device, dtype=torch.float32).repeat(self.num_probes)
            eps = torch.randn((total_states, l_patch, lat_dim), device=device, dtype=torch.float32, generator=rng)
            xt_all = ((1.0 - t_vec[:, None, None]) * x0_hat[p_idx] + t_vec[:, None, None] * eps).to(dtype)
            text_all = self.probe_text_state[p_idx]
            tmask_all = self.probe_text_mask[p_idx]
            lmask_all = torch.ones(total_states, l_patch, device=device, dtype=torch.bool)
            s_ref_all = s_ref.expand(total_states, -1, -1)
            s_mask_all = torch.ones(s_ref_all.shape[:2], device=device, dtype=torch.bool)

            v_target_all = velocity(
                self.teacher, xt_all, t_vec, text_all, tmask_all, s_ref_all, s_mask_all, lmask_all
            ).float()

        # --- Steps 1..steps: 2-phase TTR (STE support adapt -> Fixed-support exact polish) ---
        u_m0 = u_macro_0.detach().float().to(device)
        u_f0 = u_fine_0.detach().float().to(device)
        if u_m0.ndim == 1:
            u_m0 = u_m0.unsqueeze(0)
        if u_f0.ndim == 1:
            u_f0 = u_f0.unsqueeze(0)

        du_bipolar = nn.Parameter(torch.zeros(1, 8, device=device))
        du_macro_free = nn.Parameter(torch.zeros(1, self.decoder.macro_features - 8, device=device))
        du_fine = nn.Parameter(torch.zeros_like(u_f0))

        opt = torch.optim.AdamW(
            [
                {"params": [du_bipolar], "lr": lr * bipolar_lr_scale},
                {"params": [du_macro_free, du_fine], "lr": lr},
            ],
            weight_decay=0.0,
        )
        c_target = a_ref.float().to(device)[:4].unsqueeze(0)
        c_valid = (a_ref.float().to(device)[4] > 0.5).expand(1, 4)

        fixed_m_mask: torch.Tensor | None = None
        fixed_f_mask: torch.Tensor | None = None
        # Alternating interleaved subsets of size `batch_size` covering both probes & low/high timesteps
        subsets = [
            torch.tensor([0, 2, 5, 7], device=device, dtype=torch.long),
            torch.tensor([1, 3, 4, 6], device=device, dtype=torch.long),
        ]
        if total_states != 8 or batch_size >= total_states:
            subsets = [torch.arange(total_states, device=device, dtype=torch.long)]

        for step_i in range(steps):
            # Cosine LR decay
            cos_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step_i / max(steps, 1)))
            opt.param_groups[0]["lr"] = lr * bipolar_lr_scale * cos_mult
            opt.param_groups[1]["lr"] = lr * cos_mult

            if step_i == adapt_steps:
                with torch.no_grad():
                    u_m_cur = u_m0 + torch.cat([du_bipolar, du_macro_free], dim=-1)
                    u_f_cur = u_f0 + du_fine
                    _, _, z_cur = self.decoder.decode_logits(u_m_cur, u_f_cur, ste=False)
                    fixed_m_mask = z_cur[:, : self.decoder.macro_features] > 0
                    fixed_f_mask = z_cur[:, self.decoder.macro_features :] > 0

            opt.zero_grad(set_to_none=True)
            du_m = torch.cat([du_bipolar, du_macro_free], dim=-1)
            u_m = u_m0 + du_m
            u_f = u_f0 + du_fine

            in_polish = fixed_m_mask is not None
            tok_c, tok_f, z_f, rc_rms, rf_rms = self.decoder.decode_logits(
                u_m,
                u_f,
                ste=not in_polish,
                ste_slope=ste_slope,
                stopgrad_coarse=not in_polish,
                fixed_macro_mask=fixed_m_mask,
                fixed_fine_mask=fixed_f_mask,
                return_raw_rms=True,
            )

            sub = subsets[step_i % len(subsets)]
            bsz = int(sub.numel())
            # Batch full & coarse together into a single DiT forward for 2x lower kernel overhead
            spk_pair = torch.cat(
                [tok_f.to(dtype).expand(bsz, -1, -1), tok_c.to(dtype).expand(bsz, -1, -1)], dim=0
            )
            spk_mask_pair = torch.ones((2 * bsz, self.decoder.tokens), device=device, dtype=torch.bool)
            v_pair = velocity(
                self.teacher,
                xt_all[sub].repeat(2, 1, 1),
                t_vec[sub].repeat(2),
                text_all[sub].repeat(2, 1, 1),
                tmask_all[sub].repeat(2, 1),
                spk_pair,
                spk_mask_pair,
                lmask_all[sub].repeat(2, 1),
            ).float()
            v_full, v_coarse = v_pair[:bsz], v_pair[bsz:]

            spk_mask_p = torch.ones((self.num_probes, self.decoder.tokens), device=device, dtype=torch.bool)
            d_full = duration_log_frames(
                self.teacher,
                self.probe_text_state,
                self.probe_text_mask,
                tok_f.to(dtype).expand(self.num_probes, -1, -1),
                spk_mask_p,
                self.probe_dur_feats,
            ).float()

            v_tgt_b = v_target_all[sub]
            l_v = 0.8 * F.mse_loss(v_full, v_tgt_b) + 0.2 * F.mse_loss(v_coarse, v_tgt_b)
            l_d = F.mse_loss(d_full, d_target)
            l_c = concept_pair_alignment_loss(z_f[:, : self.decoder.macro_features], c_target, c_valid)
            l_anchor = (du_m.square().mean() + du_fine.square().mean()) * 0.5
            l_rms = F.relu(rc_rms - tether_coarse).square().mean() + F.relu(rf_rms - tether_full).square().mean()

            loss = l_v + 0.05 * l_d + 0.05 * l_c + 0.02 * l_anchor + 0.02 * l_rms
            loss.backward()
            nn.utils.clip_grad_norm_([du_bipolar, du_macro_free, du_fine], 1.0)
            opt.step()

        with torch.no_grad():
            u_m_fin = u_m0 + torch.cat([du_bipolar, du_macro_free], dim=-1)
            u_f_fin = u_f0 + du_fine
            tok_c_fin, tok_f_fin, z_fin = self.decoder.decode_logits(
                u_m_fin,
                u_f_fin,
                ste=False,
                fixed_macro_mask=fixed_m_mask,
                fixed_fine_mask=fixed_f_mask,
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "z_full": z_fin[0].detach(),
            "tokens_coarse": tok_c_fin[0].detach(),
            "tokens_full": tok_f_fin[0].detach(),
            "elapsed_ms": round(elapsed_ms, 1),
        }

    def refine_v2(
        self,
        ref_state: torch.Tensor,
        a_ref: torch.Tensor,
        u_macro_0: torch.Tensor,
        u_fine_0: torch.Tensor,
        *,
        s_bipolar_0: torch.Tensor | None = None,
        bipolar_tau: torch.Tensor | None = None,
        steps: int = 14,
        adapt_steps: int = 5,
        lr: float = 0.012,
        bipolar_lr_scale: float = 0.25,
        cfg_scale: float = 2.5,
        fine_candidate_k: int = 96,
        fine_candidate_scale: float = 0.25,
        macro_candidate_k: int = 32,
        macro_candidate_scale: float = 0.35,
        trust_weight: float = 0.08,
        norm_floor_weight: float = 0.02,
        tether_coarse: float = 0.78,
        tether_full: float = 0.85,
    ) -> dict:
        """Fast (~430 ms), monotonic Probe-TVD v2 refiner.

        Fixes all 4 exp/009 TTR bottlenecks:
          1. `cfg=2.5` joint-CFG 4-step rollout on `t in [0.999 -> 0.0]` for sharp formant manifold.
          2. Drops `v_coarse` & `stopgrad_coarse=True`; evaluates all `B=6` probe*time states every step.
          3. Parameter-side scaling `u_f = u_f0 + sigma_f * du_f` with Top-96 candidate mask so AdamW
             cannot cancel `ste_slope` and scramble healthy `z_fine` support.
          4. Token-space trust-region anchor + Fine norm floor + Step-0 monotonic best-objective gate.
        """
        device = self.teacher.device
        dtype = self.teacher.dtype
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_start = time.perf_counter()

        s_ref = ref_state.to(device=device, dtype=dtype)
        if s_ref.ndim == 2:
            s_ref = s_ref.unsqueeze(0)
        s_ref_p = s_ref.expand(self.num_probes, -1, -1)
        s_mask_p = torch.ones(s_ref_p.shape[:2], device=device, dtype=torch.bool)

        # --- Step 0: Joint-CFG 4-step on-manifold probe rollout + single batched V_target cache ---
        with torch.no_grad():
            d_target = duration_log_frames(
                self.teacher,
                self.probe_text_state,
                self.probe_text_mask,
                s_ref_p,
                s_mask_p,
                self.probe_dur_feats,
            ).float()
            mean_frames = float(d_target.expm1().mean().item())
            l_frames = int(max(96, min(144, round(mean_frames))))
            l_patch = math.ceil(l_frames / self.teacher.cfg.latent_patch_size)
            lat_dim = self.teacher.cfg.patched_latent_dim
            lat_mask_p = torch.ones(self.num_probes, l_patch, device=device, dtype=torch.bool)

            rng = torch.Generator(device=device).manual_seed(self.seed)
            x = torch.randn((self.num_probes, l_patch, lat_dim), device=device, dtype=dtype, generator=rng)
            ts_roll = torch.linspace(0.999, 0.0, self.rollout_steps + 1, device=device, dtype=torch.float32)

            zero_text = torch.zeros_like(self.probe_text_state)
            zero_tmask = torch.zeros_like(self.probe_text_mask)
            zero_spk = torch.zeros_like(s_ref_p)
            for s_i in range(self.rollout_steps):
                t_cur = float(ts_roll[s_i].item())
                t_nxt = float(ts_roll[s_i + 1].item())
                if cfg_scale > 0.0 and t_cur >= 0.5:
                    # Single batched cond + joint-uncond forward (B = 2 * M = 4)
                    v_pair = velocity(
                        self.teacher,
                        x.repeat(2, 1, 1),
                        torch.full((2 * self.num_probes,), t_cur, device=device, dtype=torch.float32),
                        torch.cat([self.probe_text_state, zero_text], dim=0),
                        torch.cat([self.probe_text_mask, zero_tmask], dim=0),
                        torch.cat([s_ref_p, zero_spk], dim=0),
                        torch.cat([s_mask_p, s_mask_p], dim=0),
                        lat_mask_p.repeat(2, 1),
                    ).float()
                    v_cond, v_uncond = v_pair[: self.num_probes], v_pair[self.num_probes :]
                    v_cur = v_cond + cfg_scale * (v_cond - v_uncond)
                else:
                    v_cur = velocity(
                        self.teacher,
                        x,
                        torch.full((self.num_probes,), t_cur, device=device, dtype=torch.float32),
                        self.probe_text_state,
                        self.probe_text_mask,
                        s_ref_p,
                        s_mask_p,
                        lat_mask_p,
                    ).float()
                x = (x.float() + v_cur * (t_nxt - t_cur)).to(dtype)
            x0_hat = x.float()

            k_t = len(self.timesteps)
            total_states = self.num_probes * k_t
            p_idx = torch.arange(self.num_probes, device=device).repeat_interleave(k_t)
            t_vec = torch.tensor(self.timesteps, device=device, dtype=torch.float32).repeat(self.num_probes)
            eps = torch.randn((total_states, l_patch, lat_dim), device=device, dtype=torch.float32, generator=rng)
            xt_all = ((1.0 - t_vec[:, None, None]) * x0_hat[p_idx] + t_vec[:, None, None] * eps).to(dtype)
            text_all = self.probe_text_state[p_idx]
            tmask_all = self.probe_text_mask[p_idx]
            lmask_all = torch.ones(total_states, l_patch, device=device, dtype=torch.bool)
            s_ref_all = s_ref.expand(total_states, -1, -1)
            s_mask_all = torch.ones(s_ref_all.shape[:2], device=device, dtype=torch.bool)

            v_target_all = velocity(
                self.teacher, xt_all, t_vec, text_all, tmask_all, s_ref_all, s_mask_all, lmask_all
            ).float()

        # --- Prepare initial codes, parameter-side scaling masks, and Step-0 monotonic baseline ---
        u_m0 = u_macro_0.detach().float().to(device)
        u_f0 = u_fine_0.detach().float().to(device)
        if u_m0.ndim == 1:
            u_m0 = u_m0.unsqueeze(0)
        if u_f0.ndim == 1:
            u_f0 = u_f0.unsqueeze(0)

        if s_bipolar_0 is not None:
            s_b0 = s_bipolar_0.detach().float().to(device)
            if s_b0.ndim == 1:
                s_b0 = s_b0.unsqueeze(0)
            tau_b = (
                bipolar_tau.detach().float().to(device).view(1, 4)
                if bipolar_tau is not None
                else torch.full((1, 4), 0.08, device=device)
            )
            use_antisym = True
        else:
            s_b0 = None
            tau_b = None
            use_antisym = False

        # Parameter-side candidate scaling masks (immune to AdamW coordinate normalization!)
        with torch.no_grad():
            f_order = torch.argsort(u_f0[0], descending=True)
            sigma_f = torch.zeros_like(u_f0)
            sigma_f[0, f_order[: self.decoder.k_fine]] = 1.0
            sigma_f[0, f_order[self.decoder.k_fine : min(fine_candidate_k, self.decoder.fine_features)]] = (
                fine_candidate_scale
            )

            m_free0 = u_m0[:, 8:]
            m_order = torch.argsort(m_free0[0], descending=True)
            sigma_m_free = torch.zeros_like(m_free0)
            sigma_m_free[0, m_order[: self.decoder.k_macro]] = 1.0
            sigma_m_free[0, m_order[self.decoder.k_macro : min(macro_candidate_k, m_free0.shape[1])]] = (
                macro_candidate_scale
            )

            tok_c0, tok_f0, z_f0 = self.decoder.decode_logits(u_m0, u_f0, ste=False)
            delta_f0 = torch.einsum("br,trd->btd", z_f0[:, self.decoder.macro_features :] @ self.decoder.d_fine, self.decoder.proj)
            delta_f0_rms = delta_f0.float().square().mean(dim=(1, 2)).add(1e-8).sqrt()
            tok_f0_energy = tok_f0.square().sum().clamp_min(1e-6)

            spk_mask_all = torch.ones((total_states, self.decoder.tokens), device=device, dtype=torch.bool)
            spk_mask_p = torch.ones((self.num_probes, self.decoder.tokens), device=device, dtype=torch.bool)
            # Step-0 objective is evaluated identically inside step_i == 0 (du == 0) to avoid a duplicate DiT pass.
            best_obj = float("inf")
            best_state = {
                "z_full": z_f0[0].detach().clone(),
                "tokens_coarse": tok_c0[0].detach().clone(),
                "tokens_full": tok_f0[0].detach().clone(),
                "u_macro": u_m0[0].detach().clone(),
                "u_fine": u_f0[0].detach().clone(),
                "s_bipolar": s_b0[0].detach().clone() if use_antisym else None,
                "best_step": 0,
            }

        du_bip = nn.Parameter(torch.zeros((1, 4 if use_antisym else 8), device=device))
        du_m_free = nn.Parameter(torch.zeros_like(m_free0))
        du_f = nn.Parameter(torch.zeros_like(u_f0))
        opt = torch.optim.AdamW(
            [
                {"params": [du_bip], "lr": lr * bipolar_lr_scale},
                {"params": [du_m_free, du_f], "lr": lr},
            ],
            weight_decay=0.0,
        )
        c_target = a_ref.float().to(device)[:4].unsqueeze(0)
        c_valid = (a_ref.float().to(device)[4] > 0.5).expand(1, 4)

        fixed_m_mask: torch.Tensor | None = None
        fixed_f_mask: torch.Tensor | None = None

        def build_logits(*, ste_bip: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
            if use_antisym:
                s_cur = s_b0 + du_bip
                u_guided = antisymmetric_bipolar_logits(s_cur, tau_b, ste=ste_bip)
            else:
                u_guided = u_m0[:, :8] + du_bip
            u_m = torch.cat([u_guided, m_free0 + sigma_m_free * du_m_free], dim=-1)
            u_f = u_f0 + sigma_f * du_f
            return u_m, u_f

        for step_i in range(steps):
            cos_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step_i / max(steps, 1)))
            opt.param_groups[0]["lr"] = lr * bipolar_lr_scale * cos_mult
            opt.param_groups[1]["lr"] = lr * cos_mult

            if step_i == adapt_steps:
                with torch.no_grad():
                    u_m_cur, u_f_cur = build_logits(ste_bip=False)
                    _, _, z_cur = self.decoder.decode_logits(u_m_cur, u_f_cur, ste=False)
                    fixed_m_mask = z_cur[:, : self.decoder.macro_features] > 0
                    fixed_f_mask = z_cur[:, self.decoder.macro_features :] > 0

            opt.zero_grad(set_to_none=True)
            in_polish = fixed_m_mask is not None
            u_m, u_f = build_logits(ste_bip=not in_polish)
            tok_c, tok_f, z_f, rc_rms, rf_rms = self.decoder.decode_logits(
                u_m,
                u_f,
                ste=not in_polish,
                ste_slope=1.0,
                stopgrad_coarse=False,
                fixed_macro_mask=fixed_m_mask,
                fixed_fine_mask=fixed_f_mask,
                return_raw_rms=True,
            )

            v_full = velocity(
                self.teacher,
                xt_all,
                t_vec,
                text_all,
                tmask_all,
                tok_f.to(dtype).expand(total_states, -1, -1),
                spk_mask_all,
                lmask_all,
            ).float()
            d_full = duration_log_frames(
                self.teacher,
                self.probe_text_state,
                self.probe_text_mask,
                tok_f.to(dtype).expand(self.num_probes, -1, -1),
                spk_mask_p,
                self.probe_dur_feats,
            ).float()

            l_v = F.mse_loss(v_full, v_target_all)
            l_d = F.mse_loss(d_full, d_target)
            cur_obj = float((l_v + 0.05 * l_d).detach().item())
            if cur_obj < best_obj:
                best_obj = cur_obj
                best_state = {
                    "z_full": z_f[0].detach().clone(),
                    "tokens_coarse": tok_c[0].detach().clone(),
                    "tokens_full": tok_f[0].detach().clone(),
                    "u_macro": u_m[0].detach().clone(),
                    "u_fine": u_f[0].detach().clone(),
                    "s_bipolar": (s_b0 + du_bip)[0].detach().clone() if use_antisym else None,
                    "best_step": step_i,
                }

            l_c = concept_pair_alignment_loss(z_f[:, : self.decoder.macro_features], c_target, c_valid)
            l_trust = (tok_f - tok_f0).square().sum() / tok_f0_energy
            delta_f_cur = torch.einsum(
                "br,trd->btd", z_f[:, self.decoder.macro_features :] @ self.decoder.d_fine, self.decoder.proj
            )
            delta_f_cur_rms = delta_f_cur.float().square().mean(dim=(1, 2)).add(1e-8).sqrt()
            l_norm_floor = F.relu(delta_f0_rms - delta_f_cur_rms).square().mean()
            l_rms = F.relu(rc_rms - tether_coarse).square().mean() + F.relu(rf_rms - tether_full).square().mean()

            loss = (
                l_v
                + 0.05 * l_d
                + 0.05 * l_c
                + trust_weight * l_trust
                + norm_floor_weight * l_norm_floor
                + 0.02 * l_rms
            )
            loss.backward()
            nn.utils.clip_grad_norm_([du_bip, du_m_free, du_f], 1.0)
            opt.step()

        # Evaluate final post-step state against Step-0 monotonic best gate
        with torch.no_grad():
            u_m_fin, u_f_fin = build_logits()
            tok_c_fin, tok_f_fin, z_fin = self.decoder.decode_logits(
                u_m_fin,
                u_f_fin,
                ste=False,
                fixed_macro_mask=fixed_m_mask,
                fixed_fine_mask=fixed_f_mask,
            )
            v_fin = velocity(
                self.teacher,
                xt_all,
                t_vec,
                text_all,
                tmask_all,
                tok_f_fin.to(dtype).expand(total_states, -1, -1),
                spk_mask_all,
                lmask_all,
            ).float()
            d_fin = duration_log_frames(
                self.teacher,
                self.probe_text_state,
                self.probe_text_mask,
                tok_f_fin.to(dtype).expand(self.num_probes, -1, -1),
                spk_mask_p,
                self.probe_dur_feats,
            ).float()
            fin_obj = float((F.mse_loss(v_fin, v_target_all) + 0.05 * F.mse_loss(d_fin, d_target)).item())
            if fin_obj < best_obj:
                best_state = {
                    "z_full": z_fin[0].detach().clone(),
                    "tokens_coarse": tok_c_fin[0].detach().clone(),
                    "tokens_full": tok_f_fin[0].detach().clone(),
                    "u_macro": u_m_fin[0].detach().clone(),
                    "u_fine": u_f_fin[0].detach().clone(),
                    "s_bipolar": (s_b0 + du_bip)[0].detach().clone() if use_antisym else None,
                    "best_step": steps,
                }

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        best_state["elapsed_ms"] = round(elapsed_ms, 1)
        return best_state


class PackedRefCache:
    """In-memory CSR reference cache loaded from NVMe SSD (`S_ref` bf16 + `a_ref` fp32)."""

    def __init__(self, path: Path):
        data = torch.load(path, map_location="cpu", weights_only=False)
        self.char_names: list[str] = data["char_names"]
        self.states: torch.Tensor = data["states"]  # (TotalTok, 768) bf16
        self.offsets: np.ndarray = data["offsets"].numpy()
        self.char_idx: np.ndarray = data["char_idx"].numpy()
        self.row_idx: np.ndarray = data["row_idx"].numpy()
        self.durations: np.ndarray = data["durations"].numpy()
        self.a_ref: torch.Tensor = data["a_ref"].float()  # (N_clips, 5)
        self.clip_f0_hz: np.ndarray = data["clip_f0_hz"].numpy()

        self.clips_by_char: list[list[int]] = [[] for _ in range(len(self.char_names))]
        for clip_i, c_i in enumerate(self.char_idx):
            self.clips_by_char[int(c_i)].append(clip_i)

        # Deterministic primary clip per character: closest duration to 5.0s
        self.primary_clip: list[int] = []
        for c_i in range(len(self.char_names)):
            cands = sorted(self.clips_by_char[c_i], key=lambda k: abs(float(self.durations[k]) - 5.0))
            self.primary_clip.append(cands[0])

    def get_clip_state(self, clip_i: int) -> torch.Tensor:
        return self.states[self.offsets[clip_i] : self.offsets[clip_i + 1]]

    def collate_clips(
        self,
        clip_indices: list[int],
        *,
        device: str = "cuda",
        augment: bool = False,
        frame_dropout: float = 0.0,
        acoustic_dropout: float = 0.0,
        state_noise_std: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pad selected clips into `(ref_state [B,S,768], ref_mask [B,S], a_ref [B,5])`."""
        seq_list: list[torch.Tensor] = []
        a_list: list[torch.Tensor] = []
        for ci in clip_indices:
            st = self.get_clip_state(ci)
            a = self.a_ref[ci].clone()
            if augment and rng is not None:
                n_body = st.shape[0] - 1
                if n_body > 24:
                    target_len = int(rng.integers(24, min(n_body, 76) + 1))
                    start = int(rng.integers(0, n_body - target_len + 1))
                    st = torch.cat([st[:1], st[1 + start : 1 + start + target_len]], dim=0)
                if acoustic_dropout > 0.0 and rng.random() < acoustic_dropout:
                    a.zero_()
            seq_list.append(st)
            a_list.append(a)

        max_s = max(s.shape[0] for s in seq_list)
        bsz = len(seq_list)
        padded = torch.zeros((bsz, max_s, seq_list[0].shape[-1]), dtype=torch.bfloat16)
        mask = torch.zeros((bsz, max_s), dtype=torch.bool)
        for i, st in enumerate(seq_list):
            ln = st.shape[0]
            padded[i, :ln] = st
            mask[i, :ln] = True
            if augment and frame_dropout > 0.0 and rng is not None and ln > 4:
                drop = torch.from_numpy(rng.random(ln - 1) < frame_dropout)
                mask[i, 1:ln] = ~drop
                if int(mask[i, 1:ln].sum().item()) < 2:
                    mask[i, 1 : min(ln, 3)] = True
        padded_dev = padded.to(device)
        mask_dev = mask.to(device)
        if augment and state_noise_std > 0.0:
            padded_dev = (padded_dev.float() + torch.randn_like(padded_dev, dtype=torch.float32) * state_noise_std).to(
                padded_dev.dtype
            )
            padded_dev = padded_dev.masked_fill(~mask_dev[..., None], 0)
        return padded_dev, mask_dev, torch.stack(a_list, dim=0).to(device)
