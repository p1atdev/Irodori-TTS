import json
from collections import Counter

from irodori_tts.palette_io import atomic_json, read_jsonl, write_jsonl
from prepare_speaker_inversion_dataset import assign_splits, curate_rows, finalize, group_candidates


def record(group, i, source="arknights", pcm=None):
    return {
        "sample_id": f"{group}_{i}",
        "character_group": group,
        "source": source,
        "work_id": source,
        "text": f"text {group} {i}",
        "caption": "",
        "duration_seconds": 3.0,
        "pcm_sha256": pcm or f"{group}_{i}",
        "audio_path": f"audio/{group}_{i}.flac",
    }


def config():
    return {
        "seed": 7,
        "minimum_clips": 20,
        "maximum_clips": 50,
        "minimum_characters": 2,
        "target_characters": 2,
        "utterance_split_ratios": [0.8, 0.1, 0.1],
        "sae_character_split_ratios": [0.8, 0.1, 0.1],
        "caption_policy": "test",
    }


def test_jsonl_preserves_unicode_line_separators_inside_metadata(tmp_path):
    rows = [{"metadata": "first\u2028second\u2029third\u0085fourth"}, {"text": "次の発話"}]
    path = tmp_path / "metadata.jsonl"
    write_jsonl(path, rows)
    assert read_jsonl(path) == rows


def test_duplicate_text_is_removed_within_character_only():
    a, b, c = record("a", 0), record("a", 1), record("b", 0)
    b["text"] = c["text"] = a["text"]
    groups = group_candidates([a, b, c])
    assert len(groups["a"]) == 1
    assert len(groups["b"]) == 1


def test_curation_merges_aliases_and_excludes_unresolved_labels_and_text():
    rows = [
        record("alias", 0),
        record("canonical", 1),
        record("unknown", 0),
        record("canonical", 2),
    ]
    rows[-1]["text"] = "こんにちは、{NICKNAME}。"
    characters = [{"character_group": name} for name in ("alias", "canonical", "unknown")]
    curated, planned, errors = curate_rows(
        rows,
        characters,
        {
            "character_aliases": {"alias": "canonical"},
            "exclude_characters": {"unknown": "unresolved"},
            "exclude_text_characters": ["{", "}"],
        },
    )
    assert len(curated) == 2 and all(r["character_group"] == "canonical" for r in curated)
    assert curated[0]["original_character_group"] == "alias"
    assert planned == [{"character_group": "canonical"}]
    assert len(errors) == 2


def test_utterance_and_character_splits_are_independent_and_reproducible():
    rows = [record(f"char{c}", i) for c in range(20) for i in range(20)]
    split = assign_splits(rows, config())
    again = assign_splits(list(reversed(rows)), config())
    assert {r["sample_id"]: (r["utterance_split"], r["sae_split"]) for r in split} == {
        r["sample_id"]: (r["utterance_split"], r["sae_split"]) for r in again
    }
    groups = group_candidates(split)
    assert Counter(v[0]["sae_split"] for v in groups.values()) == {
        "train": 16,
        "validation": 2,
        "test": 2,
    }
    for values in groups.values():
        assert Counter(r["utterance_split"] for r in values) == {
            "train": 16,
            "validation": 2,
            "test": 2,
        }
        assert len({r["sae_split"] for r in values}) == 1


def test_finalize_uses_backup_and_enforces_cap_and_pcm_dedup(tmp_path):
    rows = [record("large", i) for i in range(65)]
    rows += [record("short", i) for i in range(19)]
    rows += [record("backup", i) for i in range(21)]
    rows[-1]["pcm_sha256"] = rows[-2]["pcm_sha256"]
    for row in rows:
        path = tmp_path / row["audio_path"]
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"fixture")
    write_jsonl(tmp_path / "downloaded.jsonl", rows)
    atomic_json(
        tmp_path / "character_plan.json",
        {
            "quotas": {"eroge_v2": 0, "arknights": 2, "fgo": 0, "genshin": 0},
            "characters": [
                {"character_group": g, "source": "arknights"} for g in ("large", "short", "backup")
            ],
        },
    )
    finalize(config(), tmp_path)
    final = read_jsonl(tmp_path / "manifest.jsonl")
    assert Counter(r["character_group"] for r in final) == {"large": 50, "backup": 20}
    assert len({r["pcm_sha256"] for r in final}) == len(final)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["characters"] == 2 and summary["clips"] == 70
