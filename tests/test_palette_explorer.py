import copy
import json

import numpy as np
import pytest
import soundfile as sf

from irodori_tts.palette_explorer import ExplorerData


@pytest.fixture
def explorer(tmp_path):
    sf.write(tmp_path / "voice.wav", np.zeros(8000), 8000)
    clips = [
        {
            "sample_id": sample,
            "character_group": char,
            "character_label": char,
            "source": source,
            "split": split,
            "audio_path": "voice.wav",
            "transcript": sample,
            "kind": "評価参照",
            "seconds": 1.0,
        }
        for sample, char, source, split in (
            ("a1", "A", "fgo", "test"),
            ("a2", "A", "fgo", "test"),
            ("b1", "B", "genshin", "test"),
            ("c1", "C", "fgo", "validation"),
        )
    ]
    return ExplorerData(
        {"clips": clips, "feature_count": 4},
        np.tile([0, 1], (4, 1)),
        [[2, 4], [0, 2], [5, 0], [20, 1]],
        tmp_path,
    )


def test_character_frequency_and_mean_include_inactive_utterances(explorer):
    rows, clips = explorer.character("A", "test", "all")
    assert len(clips) == 2
    assert rows == [[1, "2/2", 100.0, 3.0, 4.0], [0, "1/2", 50.0, 1.0, 2.0]]
    path, transcript, features = explorer.clip("a2", "A", "test", "all")
    assert path.endswith("voice.wav") and transcript == "a2"
    assert features == [[1, 2.0]]


def test_reverse_ranking_is_scoped_and_has_explicit_denominators(explorer):
    table, rows = explorer.neuron(0, "test", "all")
    assert table == [["B", "1/1", 100.0, 5.0, 5.0], ["A", "1/2", 50.0, 1.0, 2.0]]
    assert [r["key"] for r in rows] == ["B", "A"]
    assert explorer.neuron(0, "validation", "all")[0] == [["C", "1/1", 100.0, 20.0, 20.0]]
    assert explorer.neuron(0, "test", "fgo")[0] == table[1:]
    assert explorer.neuron(3, "test", "all") == ([], [])
    assert explorer.characters("all", "fgo") == ["A", "C"]


def test_scope_counts_only_selected_clips(explorer):
    chars, clips, hits, top = explorer.scope("test", "all")
    assert chars == ["A", "B"] and len(clips) == 3
    assert hits.tolist() == [2, 2, 0, 0] and top == [0, 1]
    with pytest.raises(ValueError, match="表示範囲"):
        explorer.character("C", "test", "all")
    with pytest.raises(ValueError, match="選択したキャラ"):
        explorer.clip("b1", "A", "test", "all")
    with pytest.raises(ValueError, match="インデックス"):
        explorer.neuron(4, "test", "all")


def test_activation_statistics_count_voices_not_characters_or_strength(explorer):
    stats = explorer.activation_statistics()
    assert stats["clips"] == 3 and stats["characters"] == 2
    assert stats["hits"] == [2, 2, 0, 0]
    assert stats["histogram"] == [2, 0, 2]
    assert stats["active"] == stats["inactive"] == 2
    assert stats["mean"] == stats["median"] == 1
    assert stats["total_firings"] == 4 and stats["maximum"] == 2
    assert stats["top_indices"] == [0, 1]
    # Histogram covers every feature and conserves the number of firings.
    assert sum(stats["histogram"]) == stats["features"]
    assert sum(i * n for i, n in enumerate(stats["histogram"])) == stats["total_firings"]
    assert explorer.activation_statistics("test", "fgo")["hits"] == [1, 2, 0, 0]
    assert explorer.activation_statistics("validation", "fgo")["hits"] == [1, 1, 0, 0]


def test_activation_plots_have_correct_denominators_and_empty_states(explorer):
    from irodori_tts.palette_explorer_plots import activation_plots

    summary, rank, distribution, indices = activation_plots(explorer.activation_statistics())
    assert "2/3音声" in summary and "同率2特徴" in summary
    bars = json.loads(rank.plot)["data"][0]
    assert bars["y"] == ["#0", "#1"] and bars["x"] == [2, 2]
    assert bars["customdata"][0][1] == pytest.approx(100 * 2 / 3)
    histogram = json.loads(distribution.plot)["data"][0]
    assert histogram["x"] == [0, 2] and histogram["y"] == [2, 2]
    assert json.loads(indices.plot)["data"][0]["y"] == [2, 2, 0, 0]
    empty = activation_plots(explorer.activation_statistics("validation", "genshin"))
    assert "音声がない" in empty[0]
    assert all(json.loads(plot.plot)["data"][0]["x"] == [] for plot in empty[1:])
    explorer.values[:] = 0
    zero = activation_plots(explorer.activation_statistics())
    assert "最多発火：なし" in zero[0]
    assert json.loads(zero[2].plot)["data"][0]["y"] == [4]


def test_explorer_rejects_training_characters_and_mixed_splits(explorer):
    metadata = copy.deepcopy(explorer.metadata)
    metadata["clips"][0]["split"] = "train"
    ids = np.tile([0, 1], (4, 1))
    with pytest.raises(ValueError, match="学習キャラ"):
        ExplorerData(metadata, ids, np.ones_like(ids), explorer.root)
    metadata["clips"][0]["split"] = "validation"
    with pytest.raises(ValueError, match="split"):
        ExplorerData(metadata, ids, np.ones_like(ids), explorer.root)


def test_row_navigation_uses_row_value_after_sorting(explorer):
    import gradio as gr

    from irodori_tts.palette_explorer_ui import build_explorer

    class Store:
        models = {"test_model": {}}

        def get(self, name):
            assert name == "test_model"
            return explorer

    with gr.Blocks() as app:
        build_explorer(Store(), lambda fn: fn)
    callbacks = {f.fn.__name__: f.fn for f in app.fns.values() if f.fn}
    # The visible table may have been sorted; index need not refer to source order.
    event = gr.SelectData(
        None, {"index": [999, 2], "value": 100, "row_value": [1, "2/2", 100, 3, 4]}
    )
    result = callbacks["selected_feature"]("test_model", "test", "all", "mean", event)
    assert result[0] == 1 and result[2][0][0] == "A"
    event = gr.SelectData(
        None, {"index": [999, 0], "value": "B", "row_value": ["B", "1/1", 100, 5, 5]}
    )
    result = callbacks["selected_character"]("test_model", "test", "all", "mean", event)
    assert result[0] == "B" and result[2][0][0] == 0
    components = app.config["components"]
    assert sum(c["type"] == "dropdown" for c in components) == 7
    # Scope updates must not preprocess a character from the previous scope
    # against the newly replaced choices of the dependent dropdown.
    scopes = [f for f in app.fns.values() if f.fn and f.fn.__name__ == "scope_view"]
    assert all(len(f.inputs) == 4 for f in scopes)
    result = callbacks["scope_view"]("test_model", "validation", "fgo", "mean")
    assert result[1]["value"] == "C"
    assert result[1]["choices"] == [("C", "C")]
