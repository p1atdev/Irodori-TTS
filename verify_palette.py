"""Read-only verification of the prepared reference/pseudo cache on CPU."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

from irodori_tts.palette_io import cache_root, fingerprint, read_jsonl, safe_relative


def verify(root):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    from prepare_palette_cache import valid_cache

    torch.set_num_threads(2)
    data = json.loads((root / "dataset.json").read_text())
    manifest = read_jsonl(safe_relative(root, data["manifest"]))
    if fingerprint(manifest) != data["fingerprint"]:
        raise ValueError("Dataset fingerprint mismatch")
    group_splits = defaultdict(set)
    for row in manifest:
        group_splits[row["character_group"]].add(row["split"])
    if any(len(s) != 1 for s in group_splits.values()):
        raise ValueError("Character split leakage")
    if max(Counter(r["character_group"] for r in manifest).values()) > 2:
        raise ValueError("More than two references per character")
    reference = json.loads((root / "references.json").read_text())
    pseudo = json.loads((root / "pseudo.json").read_text())
    if not reference["complete"] or not pseudo["complete"]:
        raise ValueError("Reference/pseudo cache is incomplete")
    if (
        reference["settings"]["dataset"] != data["fingerprint"]
        or pseudo["settings"]["references"] != reference["key"]
    ):
        raise ValueError("Cache lineage mismatch")
    ref_rows = read_jsonl(safe_relative(root, reference["index"]))
    pseudo_rows = read_jsonl(safe_relative(root, pseudo["index"]))
    if (
        len(ref_rows) != len(manifest)
        or len(pseudo_rows) != len(ref_rows) * pseudo["settings"]["targets_per_reference"]
    ):
        raise ValueError("Unexpected reference/pseudo counts")
    refs = {r["sample_id"]: r for r in ref_rows}
    if len(refs) != len(ref_rows) or len({r["sample_id"] for r in pseudo_rows}) != len(pseudo_rows):
        raise ValueError("Duplicate cache record IDs")
    byte_count = 0

    def check(path, key, dims):
        nonlocal byte_count
        if not valid_cache(path, key):
            raise FileNotFoundError(path)
        values = load_file(str(path))
        for name, dim in dims.items():
            value = values[name]
            if value.shape[-1] != dim or value.numel() == 0 or not torch.isfinite(value).all():
                raise ValueError(f"Invalid tensor {name}: {path}")
        with safe_open(path, framework="pt") as handle:
            if not handle.keys():
                raise ValueError(f"Empty cache: {path}")
        byte_count += path.stat().st_size
        return values

    for row in ref_rows:
        check(
            safe_relative(root, row["reference_path"]),
            fingerprint([reference["key"], row["sha256"]]),
            {"ref_latent": 32, "speaker_state": 768},
        )
    lengths = []
    for row in pseudo_rows:
        original = refs[row["reference_id"]]
        if any(
            row[key] != original[key]
            for key in ("split", "character_group", "source", "reference_path")
        ):
            raise ValueError("Pseudo/reference identity or split mismatch")
        values = check(
            safe_relative(root, row["pseudo_path"]),
            fingerprint([pseudo["key"], row["sample_id"], row["text"], row["seed"]]),
            {"x0": 32, "text_state": 512, "duration_features": 14, "teacher_log_frames": 1},
        )
        lengths.append(values["x0"].shape[0])
    if set(Counter(r["reference_id"] for r in pseudo_rows).values()) != {
        pseudo["settings"]["targets_per_reference"]
    }:
        raise ValueError("Wrong number of targets per reference")
    return {
        "reference_clips": len(ref_rows),
        "pseudo_pairs": len(pseudo_rows),
        "reference_splits": dict(Counter(r["split"] for r in ref_rows)),
        "pseudo_splits": dict(Counter(r["split"] for r in pseudo_rows)),
        "cache_tensor_bytes": byte_count,
        "target_latent_steps_min_max": [min(lengths), max(lengths)],
        "finite_tensors": True,
        "character_split_isolation": True,
        "cache_keys_match": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root")
    args = parser.parse_args()
    print(json.dumps(verify(cache_root(args.cache_root)), indent=2))


if __name__ == "__main__":
    main()
