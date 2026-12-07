import pytest

from analyze_speaker_inversion_convergence import curves
from irodori_tts.palette_io import read_jsonl, write_jsonl


def test_convergence_uses_each_character_once_and_requires_complete_grid(tmp_path):
    characters = [{"index": i, "character_group": str(i), "source": "fixture"} for i in range(16)]
    rows = [
        {
            "character_group": str(i),
            "updates": n,
            "loss": (1 + i / 16) * (1 - n / 10000),
            "fm_mse": (1 + i / 16) * (1 - n / 10000),
            "duration_huber": 0.0,
            "duration_frames_mae": 0.0,
        }
        for i in range(16)
        for n in range(0, 2001, 100)
    ]
    write_jsonl(tmp_path / "characters.jsonl", characters)
    write_jsonl(tmp_path / "validation.jsonl", list(reversed(rows)))
    report = curves(tmp_path)
    assert report["fm_gain_0_to_2000_percent"] == pytest.approx(20)
    assert report["fm_gain_1000_to_2000_percent"] == pytest.approx(100 / 9)
    assert report["characters_improved_1000_to_2000"] == 16
    assert report["characters_best_after_1000"] == 16
    assert len(read_jsonl(tmp_path / "convergence_characters.jsonl")) == 16
    write_jsonl(tmp_path / "validation.jsonl", rows[:-1])
    with pytest.raises(AssertionError):
        curves(tmp_path)
