import copy

import pytest
import torch
from schedulefree import RAdamScheduleFree
from torch.nn import functional as F

from irodori_tts.palette import TopKSAE
from irodori_tts.palette_training import (
    BatchOrder,
    FeatureActivity,
    auxk_residual_loss,
    sae_loss,
    save_checkpoint,
)


@pytest.fixture(autouse=True)
def small_cpu_pool():
    torch.set_num_threads(2)
    torch.manual_seed(42)


def test_auxk_disabled_preserves_baseline_loss_and_gradients():
    model = TopKSAE(4, 2, 16, 3)
    baseline = copy.deepcopy(model)
    tokens = torch.randn(3, 2, 4)
    loss, _, counts = sae_loss(
        model, None, {"tokens": tokens}, {"duration_weight": 0, "summary_weight": 0.1}
    )
    reconstruction, features = baseline(tokens)
    expected = F.mse_loss(reconstruction, tokens) + 0.1 * F.mse_loss(
        reconstruction[:, 0], tokens[:, 0]
    )
    loss.backward()
    expected.backward()
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    torch.testing.assert_close(counts, (features > 0).sum(0))
    for left, right in zip(model.parameters(), baseline.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)


def test_auxk_targets_detached_residual_without_decoder_bias():
    model = TopKSAE(2, 1, 4, 1)
    with torch.no_grad():
        model.dictionary.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]]))
        model.bias.fill_(100)  # The residual decoder must not add this bias.
    scores = torch.tensor([[4.0, 3.0, 2.0, 1.0]], requires_grad=True)
    reconstruction = torch.tensor([[[4.0, 0.0]]], requires_grad=True)
    tokens = torch.tensor([[[1.0, 2.0]]], requires_grad=True)
    loss, l0 = auxk_residual_loss(
        model,
        scores,
        reconstruction,
        tokens,
        torch.tensor([False, True, False, False]),
        k=512,
    )
    # Auxiliary prediction [0,3], target residual [-3,2].
    torch.testing.assert_close(loss, torch.tensor(5.0))
    assert l0 == 1
    loss.backward()
    torch.testing.assert_close(scores.grad, torch.tensor([[0.0, 1.0, 0.0, 0.0]]))
    assert model.dictionary.grad[1].abs().sum() > 0
    assert model.dictionary.grad[[0, 2, 3]].abs().sum() == 0
    assert model.bias.grad is None
    assert reconstruction.grad is None and tokens.grad is None


def test_auxk_gives_main_inactive_encoder_features_a_gradient():
    model = TopKSAE(2, 1, 4, 1)
    with torch.no_grad():
        model.encoder.weight.zero_()
        model.encoder.bias.copy_(torch.tensor([4.0, 3.0, 2.0, 1.0]))
        model.dictionary.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]]))
    baseline = copy.deepcopy(model)
    activity = FeatureActivity(4, 2)
    activity.update(torch.tensor([0, 0, 1, 1]), 2)
    before = activity.state_dict()
    config = {"duration_weight": 0, "summary_weight": 0, "auxk_weight": 0.03125, "auxk_k": 512}
    batch = {"tokens": torch.tensor([[[1.0, 2.0]]])}
    loss, metrics, counts = sae_loss(model, None, batch, config, activity=activity)
    base_loss, _, _ = sae_loss(baseline, None, batch, {**config, "auxk_weight": 0})
    loss.backward()
    base_loss.backward()
    assert model.encoder.weight.grad[1].abs().sum() > 0
    assert baseline.encoder.weight.grad[1].abs().sum() == 0
    assert counts.tolist() == [1, 0, 0, 0]
    # Feature 0 is historically inactive, but active in this batch: exclude it.
    assert metrics["auxk_eligible_features"] == 1
    assert metrics["auxk_mse"] == 5
    torch.testing.assert_close(loss, base_loss + 0.03125 * 5)
    torch.testing.assert_close(activity.samples_since_active, before["samples_since_active"])
    activity.update(counts, 1)
    assert activity.dead_mask.tolist() == [False, True, False, False]
    assert activity.samples_seen == 3
    model.eval()
    saved = activity.state_dict()
    with torch.no_grad():
        val_loss, val_metrics, _ = sae_loss(model, None, batch, config, activity=activity)
    torch.testing.assert_close(val_loss, base_loss)
    assert val_metrics["auxk_mse"] == 0
    assert activity.samples_seen == saved["samples_seen"]
    torch.testing.assert_close(activity.samples_since_active, saved["samples_since_active"])


@pytest.mark.parametrize("has_dead", [False, True])
def test_auxk_no_dead_or_zero_scores_is_finite(has_dead):
    model = TopKSAE(2, 1, 4, 1)
    scores = torch.zeros(2, 4, requires_grad=True)
    reconstruction = torch.zeros(2, 1, 2)
    loss, l0 = auxk_residual_loss(
        model,
        scores,
        reconstruction,
        torch.ones_like(reconstruction),
        torch.full((4,), has_dead),
        k=512,
    )
    assert torch.isfinite(loss) and l0 == 0
    assert loss == (1 if has_dead else 0)


def test_feature_activity_window_and_state_validation():
    activity = FeatureActivity(3, 4)
    activity.update(torch.tensor([1, 0, 0]), 2)
    assert not activity.dead_mask.any()
    activity.update(torch.tensor([0, 1, 0]), 2)
    assert activity.dead_mask.tolist() == [False, False, True]
    activity.update(torch.tensor([0, 0, 1]), 2)
    assert activity.dead_mask.tolist() == [True, False, False]
    assert activity.samples_seen == 6
    with pytest.raises(ValueError, match="Incompatible"):
        FeatureActivity(3, 5).load_state_dict(activity.state_dict())


def test_auxk_schedulefree_checkpoint_restores_activity_and_next_update(tmp_path):
    model = TopKSAE(4, 2, 16, 2)
    optimizer = RAdamScheduleFree(model.parameters(), lr=0.001, foreach=False)
    optimizer.train()
    activity = FeatureActivity(16, 4)
    batch = {"tokens": torch.randn(2, 2, 4)}
    config = {"duration_weight": 0, "summary_weight": 0.1, "auxk_weight": 0.03125, "auxk_k": 8}

    def update(module, opt, tracker):
        opt.zero_grad()
        loss, _, counts = sae_loss(module, None, batch, config, activity=tracker)
        loss.backward()
        tracker.update(counts, 2)
        opt.step()

    for _ in range(8):
        update(model, optimizer, activity)
    assert activity.dead_mask.any()
    checkpoint = tmp_path / "sae.pt"
    save_checkpoint(
        checkpoint,
        model,
        optimizer,
        stage="sae",
        step=8,
        order=BatchOrder(17, 4),
        data_identity={},
        base_sha256="test",
        train_config=config,
        feature_activity=activity,
    )
    payload = torch.load(checkpoint, weights_only=True)
    restored = TopKSAE(**payload["model_config"])
    restored.load_state_dict(payload["model"], strict=True)
    restored_opt = RAdamScheduleFree(restored.parameters(), lr=0.001, foreach=False)
    restored_opt.load_state_dict(payload["optimizer"])
    restored_opt.train()
    restored_activity = FeatureActivity(16, 4)
    restored_activity.load_state_dict(payload["feature_activity"])
    update(model, optimizer, activity)
    update(restored, restored_opt, restored_activity)
    for left, right in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(
        activity.samples_since_active, restored_activity.samples_since_active
    )
    assert activity.samples_seen == restored_activity.samples_seen
