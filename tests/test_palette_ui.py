import copy
import json

import numpy as np
import pytest
import torch

from irodori_tts.palette import TopKSAE
from irodori_tts.palette_io import file_sha256
from irodori_tts.palette_ui import (
    PaletteRuntime,
    discover_models,
    edited_features,
    original_rows,
    set_feature,
    validate_snapshot,
)


def test_numbered_run_choices_pair_both_saes_with_final_resampler(tmp_path):
    metadata = tmp_path / "data/palette"
    metadata.mkdir(parents=True)
    run = tmp_path / "003_run"
    for stage in ("resampler", "sae"):
        (run / stage).mkdir(parents=True)
        for checkpoint in ("last.pt", "best.pt"):
            (run / stage / checkpoint).touch()
    (run / "sae/config.json").write_text(
        json.dumps({"model": {"features": 8192}, "train": {"wandb_name": "003_sae"}})
    )
    (metadata / "active_run_003.json").write_text(json.dumps({"output": str(run)}))
    choices = discover_models(tmp_path)
    assert list(choices) == ["003_sae_best", "003_sae"]
    assert all(c.resampler == run / "resampler/last.pt" for c in choices.values())
    assert all(c.feature_count == 8192 for c in choices.values())
    assert choices["003_sae_best"].sae == run / "sae/best.pt"
    assert choices["003_sae"].sae == run / "sae/last.pt"
    (run / "sae/best.pt").unlink()
    assert list(discover_models(tmp_path)) == ["003_sae"]


@pytest.fixture
def snapshot():
    return {
        "features": np.array([0, 1.25, 0, 3.5, 0, 0, 0, 0], dtype=np.float32),
        "model_name": "test_sae",
        "reference_seconds": 3,
    }


def test_unchanged_rows_and_reset_preserve_exact_activations(snapshot):
    rows = original_rows(snapshot)
    assert [r[0] for r in rows] == [3, 1]
    np.testing.assert_array_equal(edited_features(snapshot, rows), snapshot["features"])
    saved = snapshot["features"].copy()
    rows = set_feature(snapshot, rows, 3, 0)
    rows = set_feature(snapshot, rows, 7, 4.25)
    assert edited_features(snapshot, rows)[3] == 0
    assert edited_features(snapshot, rows)[7] == 4.25
    np.testing.assert_array_equal(snapshot["features"], saved)
    np.testing.assert_array_equal(edited_features(snapshot, original_rows(snapshot)), saved)


def test_added_feature_is_decoded_without_reapplying_topk(snapshot):
    model = TopKSAE(dim=2, num_tokens=2, features=8, k=2)
    rows = set_feature(snapshot, original_rows(snapshot), 7, 0.01)
    features = edited_features(snapshot, rows)
    assert np.count_nonzero(features) == 3  # More than the model's training k.
    base = model.decode(torch.from_numpy(snapshot["features"]).unsqueeze(0))
    edited = model.decode(torch.from_numpy(features).unsqueeze(0))
    expected = 0.01 * torch.nn.functional.normalize(model.dictionary, dim=1)[7].reshape(1, 2, 2)
    torch.testing.assert_close(edited - base, expected, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("index", [-1, 8, 1.5, float("nan"), float("inf"), None])
def test_invalid_indices_rejected(snapshot, index):
    with pytest.raises(ValueError, match="インデックス"):
        set_feature(snapshot, original_rows(snapshot), index, 1)


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), "hello", None, 1e100])
def test_invalid_strengths_rejected(snapshot, value):
    with pytest.raises(ValueError, match="強度"):
        set_feature(snapshot, original_rows(snapshot), 7, value)


def test_table_duplicate_index_rejected_and_original_column_ignored(snapshot):
    rows = original_rows(snapshot)
    rows[0][1] = 999
    np.testing.assert_array_equal(edited_features(snapshot, rows), snapshot["features"])
    with pytest.raises(ValueError, match="重複"):
        edited_features(snapshot, rows + [rows[0]])
    np.testing.assert_array_equal(edited_features(snapshot, []), np.zeros(8))


def test_snapshot_rejects_changed_audio_or_model(snapshot, tmp_path):
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"original reference content")
    snapshot["reference_sha256"] = file_sha256(reference)
    validate_snapshot(snapshot, "test_sae", reference)
    with pytest.raises(ValueError, match="SAEを変更"):
        validate_snapshot(snapshot, "different_model", reference)
    reference.write_bytes(b"replacement content")
    with pytest.raises(ValueError, match="参照音声が変わりました"):
        validate_snapshot(snapshot, "test_sae", reference)


def test_editing_one_session_does_not_modify_another(snapshot):
    second = copy.deepcopy(snapshot)
    before = original_rows(second)
    set_feature(snapshot, original_rows(snapshot), 3, 100)
    assert original_rows(second) == before
    with pytest.raises(ValueError, match="先に参照音声"):
        edited_features(None, [])


def test_manual_features_need_no_reference_and_reset_to_zero(tmp_path, monkeypatch):
    model = TopKSAE(dim=2, num_tokens=2, features=8, k=2)
    with torch.no_grad():
        model.bias.fill_(0.75)
    runtime = PaletteRuntime(tmp_path, {}, device="cpu")
    runtime.identities["test_sae"] = {"sae_sha256": "test"}
    monkeypatch.setattr(runtime, "_load", lambda name, progress: (None, model))
    state = runtime.manual_snapshot("test_sae")
    assert state["source"] == "manual"
    assert state["reference_sha256"] is None and state["reference_seconds"] is None
    assert original_rows(state) == []
    validate_snapshot(state, "test_sae", None)
    # Explicit manual mode does not require an audio file to exist or be readable.
    validate_snapshot(state, "test_sae", "/no/reference.wav")
    rows = set_feature(state, [], 5, 2.5)
    values = edited_features(state, rows)
    assert rows == [[5, 0.0, 2.5]] and np.count_nonzero(values) == 1
    zero = model.decode(torch.from_numpy(state["features"].copy()).unsqueeze(0))
    edited = model.decode(torch.from_numpy(values).unsqueeze(0))
    torch.testing.assert_close(zero.flatten(), model.bias)
    torch.testing.assert_close(
        (edited - zero).flatten(),
        2.5 * torch.nn.functional.normalize(model.dictionary, dim=1)[5],
    )
    assert original_rows(state) == []  # Reset clears all manually added features.
    with pytest.raises(ValueError, match="SAEを変更"):
        validate_snapshot(state, "other_sae", None)


def test_reference_snapshot_still_requires_its_audio(snapshot):
    snapshot.update(source="reference", reference_sha256="original")
    with pytest.raises(ValueError, match="参照音声が変わりました"):
        validate_snapshot(snapshot, "test_sae", None)


def test_speaker_code_preset_decodes_edits_in_the_shared_basis(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from irodori_tts.palette_speaker_codes import FORMAT, SpeakerCodePalette

    folder = tmp_path / "outputs/speaker_inversion/demo/webui"
    folder.mkdir(parents=True)
    path = folder / "preset.palette.safetensors"
    sae = TopKSAE(dim=2, num_tokens=1, features=4, k=1)
    c = torch.tensor([[1.0, 2.0]])
    w = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    sae.bias.data.copy_(torch.tensor([0.5, -0.5]))
    sae.encoder.bias.data.fill_(4)
    save_file(
        {**sae.state_dict(), "C": c, "W": w},
        path,
        metadata={
            "format": FORMAT,
            "base_sha256": "base",
            "model": json.dumps(sae.config),
            "characters": json.dumps([["キャラ", "demo:one"]]),
        },
    )
    choices = discover_models(tmp_path)
    assert choices["preset"].characters == (("キャラ", "demo:one"),)
    assert choices["preset"].feature_count == 4
    with pytest.raises(ValueError, match="ベースモデル"):
        SpeakerCodePalette(path, "different-base")
    adapter = SpeakerCodePalette(path, "base")
    runtime = PaletteRuntime(tmp_path, choices, "cpu")
    runtime.identities["preset"] = {}
    monkeypatch.setattr(runtime, "_load", lambda name, progress: (None, adapter))
    snapshot = runtime.character_snapshot("preset", "demo:one")
    validate_snapshot(snapshot, "preset", None)
    rows = original_rows(snapshot)
    assert len(rows) == 1
    np.testing.assert_allclose(snapshot["features"], sae.encode(c[:, None])[0].detach().numpy())
    index = (rows[0][0] + 1) % 4
    edited = set_feature(snapshot, rows, index, 1.25)
    z = torch.from_numpy(edited_features(snapshot, edited))[None]
    assert z.count_nonzero() == 2
    torch.testing.assert_close(
        adapter.decode(z), torch.einsum("br,trd->btd", sae.decode(z)[:, 0], w)
    )
    with pytest.raises(ValueError, match="キャラクター"):
        runtime.character_snapshot("preset", "unknown")
    with pytest.raises(ValueError, match="キャラコード"):
        runtime.extract(None, "preset")
    assert choices["preset"].sample_k is None
    with pytest.raises(ValueError, match="抽選用"):
        runtime.random_snapshot("preset")


def test_random_selection_preserves_empirical_inclusion_rates_and_strengths():
    from irodori_tts.palette_speaker_codes import TrainingFeatureSampler

    activations = np.array(
        [[1, 4, 0, 0, 0], [2, 6, 0, 0, 0], [3, 0, 5, 0, 0], [4, 0, 0, 7, 0]],
        dtype=np.float32,
    )
    sampler = TrainingFeatureSampler(activations, population=4, features=5, k=2)
    rng = np.random.default_rng(1234)
    draws = np.stack([sampler.draw(rng) for _ in range(8192)])
    assert np.all(np.count_nonzero(draws, axis=1) == 2)
    np.testing.assert_allclose((draws > 0).mean(axis=0), (activations > 0).mean(axis=0), atol=0.02)
    for i in range(activations.shape[1]):
        assert set(draws[:, i]) == set(activations[:, i])
    assert len({tuple(mask) for mask in draws > 0}) == 3
    with pytest.raises(ValueError, match="Top-K"):
        TrainingFeatureSampler(activations, population=4, features=5, k=3)

    for count, expected_rates in (
        (1, [0.5, 0.25, 0.125, 0.125, 0]),
        (3, [1, 1, 0.5, 0.5, 0]),
        (4, [1, 1, 1, 1, 0]),
    ):
        draws = np.stack([sampler.draw(rng, count) for _ in range(4096)])
        assert np.all(np.count_nonzero(draws, axis=1) == count)
        np.testing.assert_allclose((draws > 0).mean(axis=0), expected_rates, atol=0.025)
        for i in range(activations.shape[1]):
            assert set(draws[:, i]) <= {0, *activations[:, i]}
    for invalid in (0, -1, 5, 1.5, True, np.nan, np.inf):
        with pytest.raises(ValueError, match="特徴数"):
            sampler.draw(rng, invalid)


def test_code_sae_sampler_accepts_fewer_positive_features_than_topk():
    from irodori_tts.palette_speaker_codes import TrainingFeatureSampler

    activations = np.array([[2, 0, 0, 0], [1, 3, 0, 0], [0, 0, 0, 0]], dtype=np.float32)
    sampler = TrainingFeatureSampler(activations, 3, 4, k=3, require_full_k=False)
    sample = sampler.draw(np.random.default_rng(5))
    assert set(np.flatnonzero(sample)) == {0, 1}
    assert sample[0] in (1, 2) and sample[1] == 3
    with pytest.raises(ValueError, match="Top-K"):
        TrainingFeatureSampler(activations, 3, 4, k=1, require_full_k=False)


def test_residual_palette_edits_signed_activations_on_selected_character(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from irodori_tts.palette_speaker_codes import WC_FORMAT, ResidualSpeakerPalette
    from irodori_tts.palette_ui import sparse_values

    folder = tmp_path / "outputs/speaker_inversion/demo/webui"
    folder.mkdir(parents=True)
    path = folder / "signed.palette.safetensors"
    h = torch.tensor([[-0.25, 0.75, 0.0], [0.5, -0.5, 1.0]])
    skip = torch.tensor([[[1.0, 2.0]], [[3.0, -2.0]]])
    down = torch.arange(6, dtype=torch.float32).reshape(1, 3, 2)
    save_file(
        {"activations": h, "skip_tokens": skip, "down": down},
        path,
        metadata={
            "format": WC_FORMAT,
            "joint_characters": "1",
            "base_sha256": "base",
            "model": '{"features":3}',
            "characters": '[["A","a"],["B","b"]]',
        },
    )
    choices = discover_models(tmp_path)
    assert choices["signed"].signed
    runtime = PaletteRuntime(tmp_path, choices, device="cpu")
    adapter = ResidualSpeakerPalette(path, "base")
    runtime.identities["signed"] = {}
    monkeypatch.setattr(runtime, "_load", lambda name, progress: (None, adapter))
    state = runtime.character_snapshot("signed", "a")
    rows = original_rows(state)
    assert [r[0] for r in rows] == [1, 0, 2]
    np.testing.assert_array_equal(edited_features(state, rows), h[0].numpy())
    rows = set_feature(state, rows, 0, -1.5)
    edited = edited_features(state, rows)
    assert sparse_values(edited) == {"0": -1.5, "1": 0.75}
    actual = adapter.decode_character(torch.from_numpy(edited)[None], "a")
    expected = skip[:1] + torch.einsum("bh,thd->btd", h[:1], down)
    torch.testing.assert_close(actual, expected + (-1.5 + 0.25) * down[:, 0])
    torch.testing.assert_close(adapter.decode_character(torch.zeros(1, 3), "b")[0], skip[1])
    np.testing.assert_array_equal(edited_features(state, original_rows(state)), h[0].numpy())
    with pytest.raises(ValueError, match="キャラクター"):
        runtime.manual_snapshot("signed")

    drawn = runtime.random_snapshot("signed", count=2, character="b")
    assert drawn["character"] == "b" and drawn["source"] == "random" and drawn["signed"]
    assert [row[0] for row in original_rows(drawn)] == [1, 0]
    np.testing.assert_array_equal(edited_features(drawn, original_rows(drawn)), h[0].numpy())
    assert runtime.random_snapshot("signed")["character"] == "a"
    assert choices["signed"].sample_max == 2
    assert original_rows(runtime.random_snapshot("signed", count=1)) == [[1, 0.75, 0.75]]


def test_ranked_draw_uses_signed_strengths_and_frequencies_at_the_requested_rank():
    from irodori_tts.palette_speaker_codes import RankedFeatureSampler

    training = np.array([[-9, 5, 1], [8, -6, 2], [1, 7, -4], [-2, 1, -3]], dtype=np.float32)
    sampler = RankedFeatureSampler(training)
    rng = np.random.default_rng(597)
    for count in (1, 2, 3):
        selected = np.argsort(-np.abs(training), axis=1)[:, :count]
        mask = np.zeros_like(training, dtype=bool)
        np.put_along_axis(mask, selected, True, axis=1)
        draws = np.stack([sampler.draw(rng, count) for _ in range(2000)])
        assert (np.count_nonzero(draws, axis=1) == count).all()
        np.testing.assert_allclose((draws != 0).mean(0), mask.mean(0), atol=0.04)
        for i, col in enumerate(draws.T):
            assert set(col[col != 0]) == set(training[mask[:, i], i])
    for bad in (0, 4, -1, 2.5, True):
        with pytest.raises(ValueError, match="特徴数"):
            sampler.draw(rng, bad)


@pytest.mark.parametrize("mode", ["linear", "gelu"])
def test_code_sae_routes_reconstructed_code_through_both_speaker_paths(tmp_path, mode):
    from safetensors.torch import save_file

    from irodori_tts.palette_speaker_codes import WC_SAE_FORMAT, SpeakerCodePalette

    model = TopKSAE(dim=2, num_tokens=1, features=4, k=1)
    codes = torch.tensor([[0.5, -0.3]])
    w = torch.eye(2)[None]
    u = torch.tensor([[1.0, 0.0], [-2.0, 1.0]])
    v = torch.tensor([[[2.0, -1.0], [1.0, 0.5]]])
    path = tmp_path / "wc_sae.safetensors"
    save_file(
        {**model.state_dict(), "C": codes, "W": w, "up": u, "down": v},
        path,
        metadata={
            "format": WC_SAE_FORMAT,
            "mode": mode,
            "base_sha256": "base",
            "model": json.dumps(model.config),
            "characters": json.dumps([["Test", "test"]]),
        },
    )
    palette = SpeakerCodePalette(path, "base")
    # A manually edited row can have more features than training k.
    z = torch.tensor([[1.0, 2.0, 0.0, 0.0]])
    code = model.decode(z)[:, 0]
    h = code @ u
    if mode == "gelu":
        h = 2 * torch.nn.functional.gelu(h)
    torch.testing.assert_close(palette.decode(z), (code + h @ v[0])[:, None, :])
