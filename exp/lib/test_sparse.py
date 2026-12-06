"""Unit tests for ./exp/lib/sparse.py modules."""

from __future__ import annotations

import torch

from exp.lib.sparse import (
    CodeTopKSAE,
    DenseWCBank,
    DisentangledMatryoshkaBank,
    MatryoshkaSparseDictionaryBank,
    SparseDictionaryBank,
    concept_pair_alignment_loss,
    soft_rms_calibrate,
    sparse_encode_iht_nnls,
    sparse_encode_nnomp,
    topk_ste,
)


def test_topk_ste_exact_forward_and_nonzero_gradient():
    x = torch.tensor([[-0.5, 0.2, 1.5, 0.8, 2.0]], requires_grad=True)
    y = topk_ste(x, k=2, negative_slope=0.05)
    expected = torch.tensor([[0.0, 0.0, 1.5, 0.0, 2.0]])
    torch.testing.assert_close(y, expected)
    y.sum().backward()
    assert x.grad is not None
    assert x.grad[0, 2].item() == 1.0
    assert x.grad[0, 1].item() == 1.0
    assert abs(x.grad[0, 0].item() - 0.05) < 1e-6

    # Default full-slope STE gives unbiased gradient even at exact zero init
    z0 = torch.zeros((1, 5), requires_grad=True)
    y0 = topk_ste(z0, k=2)
    torch.testing.assert_close(y0, torch.zeros((1, 5)))
    (y0 * torch.tensor([[1.0, 2.0, -3.0, 4.0, 0.5]])).sum().backward()
    torch.testing.assert_close(z0.grad, torch.tensor([[1.0, 2.0, -3.0, 4.0, 0.5]]))


def test_sparse_bank_nobias_zero_init_and_k_override():
    bank = SparseDictionaryBank(
        num_characters=4,
        tokens=4,
        features=32,
        k=4,
        speaker_dim=16,
        bottleneck_dim=8,
        init_mode="zero",
        use_bias=False,
        seed=3,
    )
    assert not bank.bias.requires_grad
    assert torch.count_nonzero(bank.bias) == 0
    out = bank([0, 2], k_override=12)
    torch.testing.assert_close(out, torch.zeros_like(out))
    # Full STE allows non-zero gradients from exact zero init
    (out * torch.randn_like(out)).sum().backward()
    assert bank.logits[0].grad is not None and bank.logits[0].grad.abs().sum() > 0
    assert bank.logits[1].grad is None


def test_dense_wc_bank_shapes_and_isolation():
    bank = DenseWCBank(num_characters=5, tokens=4, code_dim=16, speaker_dim=32, seed=1)
    out = bank([0, 3])
    assert out.shape == (2, 4, 32)
    out.sum().backward()
    assert bank.codes[0].grad is not None and bank.codes[3].grad is not None
    assert bank.codes[1].grad is None and bank.codes[2].grad is None


def test_sparse_dictionary_bank_sparsity_and_unit_atoms():
    bank = SparseDictionaryBank(
        num_characters=6, tokens=4, features=32, k=5, speaker_dim=24, bottleneck_dim=12, seed=2
    )
    z = bank.sparse_codes([1, 4], ste=True)
    assert z.shape == (2, 32)
    assert (z >= 0).all()
    assert ((z > 0).sum(dim=-1) <= 5).all()
    norms = bank.unit_dictionary().norm(dim=1)
    torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5)

    out = bank([1, 4])
    assert out.shape == (2, 4, 24)
    out.sum().backward()
    assert bank.logits[1].grad is not None and bank.logits[0].grad is None
    assert bank.dictionary.grad is not None and bank.proj.grad is not None


def test_nnomp_recovers_exact_sparse_signal():
    torch.manual_seed(42)
    F_dim, R_dim, k = 64, 32, 4
    D = torch.nn.functional.normalize(torch.randn(F_dim, R_dim), dim=1)
    bias = torch.randn(R_dim) * 0.1
    z_true = torch.zeros(6, F_dim)
    for i in range(6):
        idx = torch.randperm(F_dim)[:k]
        z_true[i, idx] = torch.rand(k) + 0.5
    targets = z_true @ D + bias[None]

    z_hat = sparse_encode_nnomp(targets, D, bias, k=k)
    assert (z_hat >= 0).all()
    assert ((z_hat > 0).sum(dim=-1) <= k).all()
    recon = z_hat @ D + bias[None]
    r2 = 1.0 - (recon - targets).square().sum() / (targets - bias).square().sum()
    assert r2.item() > 0.999

    # Also check IHT+NNLS achieves high recovery (>0.90)
    z_iht = sparse_encode_iht_nnls(targets, D, bias, k=k, iht_steps=120)
    recon_iht = z_iht @ D + bias[None]
    r2_iht = 1.0 - (recon_iht - targets).square().sum() / (targets - bias).square().sum()
    assert r2_iht.item() > 0.90


def test_nnomp_weighted_metric_beats_unweighted_in_token_space():
    torch.manual_seed(7)
    sae = CodeTopKSAE(dim=24, features=48, k=4, seed=7)
    D = sae.decoder_rows().detach()
    bias = torch.zeros(24)
    # Create an anisotropic projection M that heavily weights the first 4 dims
    scales = torch.cat([torch.full((4,), 20.0), torch.full((20,), 0.2)])
    M = torch.diag(scales)
    targets = torch.randn(8, 24)

    z_unweighted = sparse_encode_nnomp(targets, D, bias, k=4, metric_matrix=None)
    z_weighted = sparse_encode_nnomp(targets, D, bias, k=4, metric_matrix=M)
    err_unweighted = ((z_unweighted @ D - targets) @ M.T).square().mean().item()
    err_weighted = ((z_weighted @ D - targets) @ M.T).square().mean().item()
    assert err_weighted < err_unweighted


def test_matryoshka_sparse_bank_nested_sparsity_and_gradients():
    bank = MatryoshkaSparseDictionaryBank(
        num_characters=4,
        tokens=4,
        features=40,
        macro_features=12,
        k_macro=3,
        k_fine=5,
        speaker_dim=16,
        bottleneck_dim=8,
        init_mode="zero",
        use_bias=False,
        seed=5,
    )
    with torch.no_grad():
        for p in bank.logits:
            p.uniform_(0.1, 1.0)
    z_coarse, z_full = bank.nested_sparse_codes([0, 2], ste=True)
    assert ((z_coarse > 0).sum(dim=-1) == 3).all()
    assert (z_coarse[:, 12:] == 0).all()
    assert ((z_full > 0).sum(dim=-1) == 8).all()
    assert ((z_full[:, :12] > 0).sum(dim=-1) == 3).all()
    assert ((z_full[:, 12:] > 0).sum(dim=-1) == 5).all()

    t_c, t_f = bank.forward_nested([0, 2])
    assert t_c.shape == (2, 4, 16) and t_f.shape == (2, 4, 16)
    (0.35 * t_c.sum() + 0.65 * t_f.sum()).backward()
    assert bank.logits[0].grad is not None and bank.logits[1].grad is None
    assert bank.dictionary.grad is not None and bank.proj.grad is not None


def test_disentangled_matryoshka_stopgrad_and_norm_calibration():
    anchor = torch.randn(4, 16)
    anchor = anchor / anchor.square().mean(dim=-1, keepdim=True).sqrt() * 0.65
    bank = DisentangledMatryoshkaBank(
        num_characters=4,
        anchor_bias=anchor,
        tokens=4,
        features=40,
        macro_features=12,
        k_macro=3,
        k_fine=5,
        speaker_dim=16,
        bottleneck_dim=8,
        target_rms=0.708,
        rms_headroom=0.25,
        seed=9,
    )
    assert not bank.bias.requires_grad
    with torch.no_grad():
        for p in bank.logits:
            p.uniform_(0.1, 1.0)

    # Verify stopgrad_coarse=True blocks L_full gradients from reaching macro logits/atoms
    t_c, t_f, z_f = bank.forward_nested([0, 2], stopgrad_coarse=True)
    t_f.sum().backward()
    macro_grad = bank.logits[0].grad[:12].abs().sum().item()
    fine_grad = bank.logits[0].grad[12:].abs().sum().item()
    assert macro_grad == 0.0 and fine_grad > 0.0

    # Verify soft_rms_calibrate caps large inputs smoothly below target_rms + headroom
    huge = torch.randn(2, 4, 16) * 10.0
    cal = soft_rms_calibrate(huge, target_rms=0.708, headroom=0.25)
    cal_rms = cal.square().mean(dim=-1).sqrt()
    assert (cal_rms < 0.708 + 0.25 + 1e-4).all()

    # Verify orthogonality & concept alignment losses are finite and differentiable
    bank.zero_grad()
    t_c2, t_f2, z_f2 = bank.forward_nested([0, 2], stopgrad_coarse=True)
    loss = t_c2.square().mean() + t_f2.square().mean() + 0.1 * bank.orthogonality_loss() + 0.05 * concept_pair_alignment_loss(
        z_f2[:, :12], torch.tensor([[1.5, -0.8], [-1.2, 0.9]])
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert bank.logits[0].grad[:12].abs().sum() > 0.0
