import numpy as np
import torch

from evaluate_palette import compare_characters, reconstruction_metrics


def test_reconstruction_baseline_and_dead_feature_definition():
    x = torch.tensor([[1.0, 3.0], [3.0, 1.0]])
    mean = x.mean(0)
    features = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    exact = reconstruction_metrics(x, x, features, mean, mean)
    assert exact["variance_recovered_train_mean"] == 1
    assert exact["unused_features"] == 1
    assert exact["one_hit_features"] == 2
    constant = reconstruction_metrics(x, mean.expand_as(x), features, mean, mean)
    assert constant["variance_recovered_train_mean"] == 0


def test_same_character_control_excludes_other_sources_and_splits():
    rows = [
        {"sample_id": "a", "source": "game", "split": "test"},
        {"sample_id": "b", "source": "game", "split": "test"},
        {"sample_id": "c", "source": "other", "split": "test"},
        {"sample_id": "d", "source": "game", "split": "train"},
    ]
    features = torch.tensor([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    alt = [
        {
            "anchor_id": "a",
            "character_group": "game:a",
            "source": "game",
            "anchor_split": "test",
            "sample_id": "alternate-a",
        }
    ]
    summary, pairs = compare_characters(
        rows, features, features, alt, features[:1], features[:1], "cpu"
    )
    record = pairs[0]
    assert record["gallery_size"] == 2
    assert record["shared_fraction"] == 1
    assert record["jaccard"] == 1
    assert record["negative_shared_fraction"] == 0
    assert record["negative_jaccard"] == 0
    assert record["top1_credit"] == 1
    assert record["chance_top1"] == 0.5
    np.testing.assert_allclose(summary["unseen_characters"]["overlap_lift_ci95"], [1, 1])
