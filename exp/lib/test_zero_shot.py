"""Unit tests for exp/lib/zero_shot.py."""

from __future__ import annotations

import torch

from exp.lib.zero_shot import (
    FrozenPaletteDecoder,
    PaletteZeroShotEncoder,
    balanced_sparse_logit_loss,
)


def test_frozen_decoder_and_zero_shot_encoder_shapes_gating_and_grads():
    torch.manual_seed(42)
    decoder = FrozenPaletteDecoder(
        dictionary=torch.randn(80, 32),
        proj=torch.randn(8, 32, 64) * 0.1,
        effective_bias=torch.randn(8, 64) * 0.65,
        macro_features=16,
        k_macro=4,
        k_fine=8,
        num_bipolar_pairs=4,
    )
    # Frozen decoder has zero trainable parameters
    assert sum(p.numel() for p in decoder.parameters() if p.requires_grad) == 0

    enc = PaletteZeroShotEncoder(
        speaker_dim=64,
        dim=48,
        heads=4,
        depth=2,
        num_macro_queries=4,
        num_fine_queries=6,
        code_dim=32,
        macro_features=16,
        fine_features=64,
        fine_query_proj_dim=16,
    )
    ref = torch.randn(3, 20, 64)
    mask = torch.ones(3, 20, dtype=torch.bool)
    mask[0, 12:] = False
    mask[2, 15:] = False
    a_ref = torch.tensor(
        [
            [1.2, -0.5, 0.3, -0.8, 1.0],
            [-1.5, 0.9, -0.4, 0.2, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )

    u_m, u_f, h_m, h_f = enc(ref, mask, a_ref, decoder)
    assert u_m.shape == (3, 16) and u_f.shape == (3, 64)
    assert h_m.shape == (3, 32) and h_f.shape == (3, 32)

    tc, tf, zf, rc_rms, rf_rms = decoder.decode_logits(
        u_m, u_f, ste=True, ste_slope=0.5, stopgrad_coarse=True, return_raw_rms=True
    )
    assert tc.shape == (3, 8, 64) and tf.shape == (3, 8, 64) and zf.shape == (3, 80)
    assert ((zf[:, :16] > 0).sum(dim=-1) <= 4).all()
    assert ((zf[:, 16:] > 0).sum(dim=-1) <= 8).all()
    # Structural Pole Winner Gating: zero opposite-pole co-activations
    for p in range(4):
        assert not ((zf[:, 2 * p] > 0) & (zf[:, 2 * p + 1] > 0)).any()

    # Exact consistency between decode_logits(ste=False) and decode_sparse(z_full)
    _, tf_eval, zf_eval = decoder.decode_logits(u_m, u_f, ste=False)
    torch.testing.assert_close(tf_eval, decoder.decode_sparse(zf_eval))

    # Balanced sparse logit loss & gradient flow through encoder
    z_star = torch.zeros(3, 80)
    z_star[:, :4] = 0.5
    z_star[:, 16:24] = 0.4
    loss = tf.square().mean() + tc.square().mean() + balanced_sparse_logit_loss(u_m, u_f, z_star, macro_features=16).mean()
    loss.backward()
    assert enc.in_proj.weight.grad is not None and enc.in_proj.weight.grad.abs().sum() > 0
    assert enc.ac_shortcut.weight.grad is not None

    # Fixed-support exact polish respects binary mask strictly
    m_mask = zf_eval[:, :16] > 0
    f_mask = zf_eval[:, 16:] > 0
    _, _, z_pol = decoder.decode_logits(u_m + 5.0, u_f + 5.0, fixed_macro_mask=m_mask, fixed_fine_mask=f_mask)
    assert ((z_pol[:, :16] > 0) <= m_mask).all()
    assert ((z_pol[:, 16:] > 0) <= f_mask).all()
