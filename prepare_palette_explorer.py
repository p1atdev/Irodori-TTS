"""Build the SSD held-out feature explorer from verified evaluation outputs."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from safetensors import safe_open

from irodori_tts.palette_explorer import ExplorerData, character_name
from irodori_tts.palette_io import (
    atomic_json,
    configure_cache,
    file_sha256,
    fingerprint,
    read_jsonl,
    require_space,
    safe_relative,
)
from irodori_tts.palette_ui import discover_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root")
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = configure_cache(args.cache_root) / "webui/explorer"
    root.mkdir(parents=True, exist_ok=True)
    dataset = args.workspace / "data/palette/dataset"
    manifest = {r["sample_id"]: r for r in read_jsonl(dataset / "manifest.jsonl")}
    trained = {r["character_group"] for r in manifest.values() if r["split"] == "train"}
    reports = {}
    for path in (args.workspace / "outputs/palette_evaluation").glob("**/metrics.json"):
        report = json.loads(path.read_text())
        if "sae_sha256" in report and "same_character" in report:
            reports[report["sae_sha256"]] = (path.parent, report)
    catalog = {"format_version": 1, "models": {}}
    hashes = {}
    for name, choice in discover_models(args.workspace).items():
        if choice.resampler is None:
            continue

        def identity(path):
            path = path.resolve()
            if path not in hashes:
                hashes[path] = file_sha256(path)
            stat = path.stat()
            return {
                "path": str(path),
                "sha256": hashes[path],
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }

        sae, resampler = identity(choice.sae), identity(choice.resampler)
        if sae["sha256"] not in reports:
            continue
        folder, report = reports[sae["sha256"]]
        assert report["resampler_sha256"] == resampler["sha256"]
        clips, ids, values = [], [], []
        references = {r["sample_id"]: r for r in read_jsonl(folder / "samples.jsonl")}
        sources = [
            (list(references.values()), folder / "evaluation_tensors.safetensors", False),
            (
                read_jsonl(folder / "alternate_manifest.jsonl"),
                folder / "alternate_tensors.safetensors",
                True,
            ),
        ]
        for rows, tensors, alternate in sources:
            with safe_open(tensors, framework="np") as handle:
                feature_ids, strengths = handle.get_tensor("indices"), handle.get_tensor("values")
            assert len(rows) == len(feature_ids)
            for i, row in enumerate(rows):
                split = row["anchor_split"] if alternate else row["split"]
                if split not in ("test", "validation"):
                    continue
                original = manifest[row["anchor_id"]] if alternate else manifest[row["sample_id"]]
                assert (
                    split == original["split"]
                    and row["character_group"] == original["character_group"]
                )
                assert row["character_group"] not in trained
                audio_row = row if alternate else original
                audio = (
                    Path(row["audio_path"])
                    if alternate
                    else safe_relative(dataset, original["audio_path"])
                )
                assert file_sha256(audio) == audio_row["sha256"]
                relative = Path("audio") / (audio_row["sha256"] + audio.suffix.lower())
                target = root / relative
                if not target.exists() or file_sha256(target) != audio_row["sha256"]:
                    require_space(root, audio.stat().st_size)
                    target.parent.mkdir(exist_ok=True)
                    temporary = target.with_suffix(target.suffix + ".tmp")
                    shutil.copy2(audio, temporary)
                    temporary.replace(target)
                clips.append(
                    {
                        "sample_id": row["sample_id"],
                        "character_group": row["character_group"],
                        "character_label": character_name(original),
                        "source": original["source"],
                        "split": split,
                        "kind": "別発話" if alternate else "評価参照",
                        "audio_path": str(relative),
                        "audio_sha256": audio_row["sha256"],
                        "transcript": audio_row["transcript"],
                        "seconds": audio_row["duration_seconds"],
                    }
                )
                ids.append(feature_ids[i])
                values.append(strengths[i])
        metadata = {
            "model_name": name,
            "feature_count": choice.feature_count,
            "sae_sha256": sae["sha256"],
            "resampler_sha256": resampler["sha256"],
            "clips": clips,
        }
        indices, activation = np.asarray(ids), np.asarray(values)
        data = ExplorerData(metadata, indices, activation, root)
        key = fingerprint(
            {"metadata": metadata, "evaluation_arrays": [file_sha256(p) for _, p, _ in sources]}
        )
        target = root / key[:20]
        target.mkdir(exist_ok=True)
        atomic_json(target / "metadata.json", metadata)
        with (target / "activations.tmp").open("wb") as handle:
            np.savez_compressed(handle, indices=indices, values=activation)
        (target / "activations.tmp").replace(target / "activations.npz")
        catalog["models"][name] = {
            "sae": sae,
            "resampler": resampler,
            "metadata": str((target / "metadata.json").relative_to(root)),
            "arrays": str((target / "activations.npz").relative_to(root)),
        }
        print(
            json.dumps(
                {
                    "model": name,
                    "characters": len(data.groups),
                    "clips": len(clips),
                    "test_characters": len(data.characters()),
                }
            ),
            flush=True,
        )
    if not catalog["models"]:
        raise ValueError(
            "対応する評価結果がありません。先にevaluate_palette.pyを実行してください。"
        )
    atomic_json(root / "catalog.json", catalog)
    print("Explorer cache:", root)


if __name__ == "__main__":
    main()
