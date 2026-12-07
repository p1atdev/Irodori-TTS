import copy
from collections import Counter
from dataclasses import asdict

import pytest
import torch
from schedulefree import RAdamScheduleFree

from irodori_tts.config import ModelConfig
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.palette import PaletteAdapter, TopKSAE, VoiceResampler
from irodori_tts.palette_io import require_space, safe_relative
from irodori_tts.palette_training import (
    BatchOrder,
    resampler_loss,
    sae_flow_matching_loss,
    sae_loss,
    save_checkpoint,
)
from prepare_palette_dataset import canonical_character, select_diverse, split_characters


@pytest.fixture(autouse=True)
def small_cpu_pool():
    torch.set_num_threads(2)
    torch.manual_seed(42)


def tiny_base():
    cfg = ModelConfig(
        latent_dim=4,
        model_dim=32,
        num_layers=2,
        num_heads=4,
        mlp_ratio=2,
        text_dim=16,
        text_layers=1,
        text_heads=2,
        text_vocab_size=40,
        speaker_dim=16,
        speaker_layers=1,
        speaker_heads=2,
        use_speaker_condition=True,
        use_caption_condition=True,
        caption_dim=16,
        caption_layers=1,
        caption_heads=2,
        caption_vocab_size=40,
        timestep_embed_dim=16,
        adaln_rank=8,
        use_duration_predictor=True,
        duration_hidden_dim=16,
        duration_layers=1,
        duration_attention_heads=2,
        duration_architecture="token_sum_dual_adarn_zero_no_aux",
    )
    model = TextToLatentRFDiT(cfg)
    # Real checkpoints have nonzero denoising gates/output; fresh DiTs zero-init them.
    for parameter in model.parameters():
        if parameter.ndim > 1:
            torch.nn.init.normal_(parameter, std=0.1)
    return model.requires_grad_(False).eval()


def tiny_batch():
    return {
        "x0": torch.randn(2, 8, 4),
        "latent_mask": torch.tensor([[True] * 8, [True] * 5 + [False] * 3]),
        "speaker": torch.randn(2, 7, 16),
        "speaker_mask": torch.tensor([[True] * 7, [True] * 4 + [False] * 3]),
        "text_state": torch.randn(2, 5, 16),
        "text_mask": torch.tensor([[True] * 5, [True] * 3 + [False] * 2]),
        "duration_features": torch.randn(2, 14),
    }


def test_resampler_ignores_padding_and_rejects_empty():
    adapter = VoiceResampler(16, 3, 2, 2).eval()
    state = torch.randn(2, 5, 16)
    mask = torch.ones(2, 5, dtype=torch.bool)
    expected = adapter(state, mask)
    padded = torch.cat([state, torch.full((2, 4, 16), float("nan"))], dim=1)
    padded_mask = torch.cat([mask, torch.zeros(2, 4, dtype=torch.bool)], dim=1)
    torch.testing.assert_close(adapter(padded, padded_mask), expected)
    with pytest.raises(ValueError, match="valid leading"):
        adapter(state, torch.zeros_like(mask))


def test_sae_topk_and_edit_round_trip():
    sae = TopKSAE(16, 3, 64, 5)
    reconstruction, features = sae(torch.randn(4, 3, 16))
    assert reconstruction.shape == (4, 3, 16)
    assert (features >= 0).all() and ((features > 0).sum(-1) <= 5).all()
    reconstruction.square().mean().backward()
    assert sae.encoder.weight.grad.abs().sum() > 0
    assert sae.dictionary.grad.abs().sum() > 0
    palette = PaletteAdapter(VoiceResampler(16, 3, 1, 2), sae)
    inputs = torch.randn(1, 7, 16)
    mask = torch.ones(1, 7, dtype=torch.bool)
    a, _ = palette(inputs, mask, {3: 0})
    b, _ = palette(inputs, mask, {3: 10})
    assert not torch.allclose(a, b)


def test_frozen_eval_dit_backpropagates_with_checkpointing():
    base = tiny_base()
    adapter = VoiceResampler(16, 3, 1, 2)
    clone = copy.deepcopy(adapter)
    config = {"duration_weight": 0.1, "summary_weight": 0.1}
    batch = tiny_batch()
    base.set_gradient_checkpointing(False)
    loss, _, _ = resampler_loss(
        adapter, base, batch, config, generator=torch.Generator().manual_seed(5)
    )
    loss.backward()
    base.set_gradient_checkpointing(True)
    other, _, _ = resampler_loss(
        clone, base, batch, config, generator=torch.Generator().manual_seed(5)
    )
    other.backward()
    torch.testing.assert_close(loss, other)
    for left, right in zip(adapter.parameters(), clone.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad)
    assert adapter.output.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in base.parameters())
    assert not base.training
    # Also isolate velocity supervision: auxiliary losses cannot hide a broken path.
    adapter.zero_grad()
    loss, _, _ = resampler_loss(adapter, base, batch, {"duration_weight": 0, "summary_weight": 0})
    loss.backward()
    assert adapter.output.weight.grad.abs().sum() > 0


def test_sae_duration_gradient():
    base = tiny_base()
    sae = TopKSAE(16, 3, 64, 5)
    batch = tiny_batch()
    batch["tokens"] = torch.randn(2, 3, 16)
    loss, metrics, _ = sae_loss(sae, base, batch, {"duration_weight": 0.1, "summary_weight": 0.1})
    loss.backward()
    assert torch.isfinite(loss) and metrics["duration_mse"] > 0
    assert all(p.grad is None for p in base.parameters())


def test_sae_fm_backpropagates_through_frozen_dit_and_checkpointing():
    base = tiny_base()
    model = TopKSAE(16, 4, 64, 16)
    clone = copy.deepcopy(model)
    batch = tiny_batch()
    tokens = torch.randn(2, 4, 16)
    base.set_gradient_checkpointing(False)
    fm, _ = sae_flow_matching_loss(
        base, model(tokens)[0], batch, generator=torch.Generator().manual_seed(18)
    )
    fm.backward()
    base.set_gradient_checkpointing(True)
    checkpointed, _ = sae_flow_matching_loss(
        base, clone(tokens)[0], batch, generator=torch.Generator().manual_seed(18)
    )
    checkpointed.backward()
    torch.testing.assert_close(fm, checkpointed)
    assert model.encoder.weight.grad.abs().sum() > 0
    assert model.dictionary.grad.abs().sum() > 0
    assert all(p.grad is None for p in base.parameters())
    for left, right in zip(model.parameters(), clone.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad)
    config = {"duration_weight": 0.1, "summary_weight": 0.1, "fm_weight": 0.7}
    batch["tokens"] = tokens
    loss, metrics, _ = sae_loss(
        model, base, batch, config, generator=torch.Generator().manual_seed(18)
    )
    expected = (
        metrics["reconstruction_mse"]
        + 0.1 * metrics["summary_mse"]
        + 0.1 * metrics["duration_mse"]
        + 0.7 * metrics["fm_mse"]
    )
    torch.testing.assert_close(loss, expected)
    assert metrics["fm_mse"] > 0


def test_sae_fm_target_is_noise_minus_x0_and_padding_is_ignored(monkeypatch):
    from types import SimpleNamespace

    from irodori_tts import palette_training

    captured = {}

    def predict(base, x, t, text, text_mask, speaker, speaker_mask, latent_mask):
        captured.update(x=x.detach(), t=t.detach())
        return torch.zeros_like(x)

    monkeypatch.setattr(palette_training, "velocity", predict)
    base, batch = SimpleNamespace(dtype=torch.float32), tiny_batch()
    tokens = torch.randn(2, 4, 16)
    loss, nmse = sae_flow_matching_loss(
        base, tokens, batch, generator=torch.Generator().manual_seed(19)
    )
    rng = torch.Generator().manual_seed(19)
    t = torch.randn(2, generator=rng).sigmoid().clamp(0.001, 0.999)
    noise = torch.randn(batch["x0"].shape, generator=rng)
    expected_x = ((1 - t[:, None, None]) * batch["x0"] + t[:, None, None] * noise).masked_fill(
        ~batch["latent_mask"][..., None], 0
    )
    torch.testing.assert_close(captured["x"], expected_x)
    expected_loss = palette_training.masked_mse(
        torch.zeros_like(noise), noise - batch["x0"], batch["latent_mask"]
    )
    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(nmse, torch.tensor(1.0))
    batch["x0"][~batch["latent_mask"]] = 1000
    repeated, _ = sae_flow_matching_loss(
        base, tokens, batch, generator=torch.Generator().manual_seed(19)
    )
    torch.testing.assert_close(loss, repeated)


def test_schedulefree_save_resume_preserves_update(tmp_path):
    model = VoiceResampler(16, 3, 1, 2)
    optimizer = RAdamScheduleFree(model.parameters(), lr=0.001, foreach=False)
    optimizer.train()
    inputs, target = torch.randn(2, 5, 16), torch.randn(2, 3, 16)
    mask = torch.ones(2, 5, dtype=torch.bool)

    def update(module, opt):
        opt.zero_grad()
        (module(inputs, mask) - target).square().mean().backward()
        opt.step()

    for _ in range(8):
        update(model, optimizer)
    order = BatchOrder(17, 4)
    order.next(13)
    checkpoint = tmp_path / "test.pt"
    save_checkpoint(
        checkpoint,
        model,
        optimizer,
        stage="resampler",
        step=8,
        order=order,
        data_identity={"cache": "test"},
        base_sha256="test",
        train_config={},
        best_validation={"metric": "loss", "value": 0.25, "step": 7},
    )
    payload = torch.load(checkpoint, weights_only=True)
    assert payload["best_validation"] == {"metric": "loss", "value": 0.25, "step": 7}
    restored = VoiceResampler(**payload["model_config"])
    restored.load_state_dict(payload["model"])
    restored_opt = RAdamScheduleFree(restored.parameters(), lr=0.001, foreach=False)
    restored_opt.load_state_dict(payload["optimizer"])
    restored_opt.train()
    update(model, optimizer)
    update(restored, restored_opt)
    for left, right in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)
    restored_order = BatchOrder(17, 7)
    restored_order.load_state_dict(payload["order"])
    assert order.next(12) == restored_order.next(12)


def test_selection_split_identity():
    rows = []
    for source in ("eroge_v2", "arknights", "fgo", "genshin"):
        for character in range(12):
            for clip in range(4):
                rows.append(
                    {
                        "source": source,
                        "work_id": f"w{character % 3}",
                        "character_group": f"{source}:{character}",
                        "transcript": f"line{clip}",
                    }
                )
    selected = []
    for source in ("eroge_v2", "arknights", "fgo", "genshin"):
        selected.extend(select_diverse([r for r in rows if r["source"] == source], 20, 5))
    assert max(Counter(r["character_group"] for r in selected).values()) == 2
    split_characters(selected, 5)
    groups = {}
    for row in selected:
        previous = groups.setdefault(row["character_group"], row["split"])
        assert previous == row["split"]
    assert canonical_character("eroge_v2", {"char_id": "", "source_dataset": "a"}, {}) is None
    assert canonical_character(
        "arknights", {"char_id": "char_123_chen2"}, {}
    ) == canonical_character("arknights", {"char_id": "char_456_chen"}, {})
    assert canonical_character(
        "fgo", {"char_id": 1, "char_jpname": "同じキャラ"}, {}
    ) == canonical_character("fgo", {"char_id": 2, "char_jpname": "同じキャラ"}, {})


def test_cache_path_and_space_guards(tmp_path):
    with pytest.raises(ValueError, match="escapes"):
        safe_relative(tmp_path, "../other")
    with pytest.raises(OSError, match="Insufficient space"):
        require_space(tmp_path, 10**18)


def test_cache_rejects_nonfinite_and_wrong_producer(tmp_path):
    from prepare_palette_cache import save_tensors, valid_cache

    path = tmp_path / "state.safetensors"
    with pytest.raises(ValueError, match="Non-finite"):
        save_tensors(path, {"x0": torch.tensor([float("nan")])}, "first")
    assert not path.exists()
    save_tensors(path, {"x0": torch.ones(3, 4)}, "first")
    assert valid_cache(path, "first")
    with pytest.raises(ValueError, match="Stale cache"):
        valid_cache(path, "second")


def test_separate_duration_head_matches_base(tmp_path):
    from irodori_tts.palette_runtime import duration_log_frames, load_duration_model

    base = tiny_base()
    path = tmp_path / "base.pt"
    torch.save({"model": base.state_dict(), "model_config": asdict(base.cfg)}, path)
    head = load_duration_model(path, "cpu", "fp32")
    batch = tiny_batch()
    arguments = (
        batch["text_state"],
        batch["text_mask"],
        batch["speaker"],
        batch["speaker_mask"],
        batch["duration_features"],
    )
    torch.testing.assert_close(
        duration_log_frames(base, *arguments), duration_log_frames(head, *arguments)
    )
    assert all(not parameter.requires_grad for parameter in head.parameters())


def test_residual_sae_edits_preserve_original_token_mean():
    torch.manual_seed(194)
    model = TopKSAE(dim=6, num_tokens=4, features=12, k=3, preserve_token_mean=True)
    tokens = torch.randn(5, 4, 6)
    mean = tokens.mean(1, keepdim=True)
    offsets = torch.randn_like(mean)
    rec, z = model(tokens)
    shifted, shifted_codes = model(tokens + offsets)
    torch.testing.assert_close(shifted_codes, z)
    torch.testing.assert_close(shifted, rec + offsets)
    torch.testing.assert_close(rec.mean(1, keepdim=True), mean)
    assert ((z > 0).sum(1) <= 3).all()
    # Arbitrary sparse-code edits must leave the mean fixed, even after optimizer updates.
    rec.square().mean().backward()
    assert model.dictionary.grad.norm() > 0 and model.encoder.weight.grad.norm() > 0
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    edited = model.decode(4 * z.detach(), mean)
    torch.testing.assert_close(edited.mean(1, keepdim=True), mean)
    torch.testing.assert_close(model.decoder_rows().norm(dim=1), torch.ones(12))
    with pytest.raises(ValueError, match="original token mean"):
        model.decode(z.detach())
