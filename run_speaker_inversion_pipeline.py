"""Run a resumable speaker bank job through training, held-out evaluation and verification."""

from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file

from irodori_tts.palette_io import atomic_json, file_sha256, read_jsonl
from irodori_tts.speaker_inversion import load_speaker_inversion_payload


def verify(output):
    identity = json.loads((output / "run.json").read_text())
    cfg = identity["config"]
    characters = identity["characters"]
    summary = json.loads((output / "training_summary.json").read_text())
    state = torch.load(output / "trainer_last.pt", map_location="cpu", weights_only=True)
    assert state["identity"] == identity
    assert summary["complete"] and state["complete"]
    assert len(characters) == summary["characters"]
    assert state["sampler"]["updates"] == [cfg["updates_per_character"]] * len(characters)
    assert len(state["optimizer"]["state"]) == len(characters)
    assert all(
        int(v["step"]) == cfg["updates_per_character"] for v in state["optimizer"]["state"].values()
    )
    best = load_file(str(output / "best.bank.safetensors"))
    assert best["embeddings"].shape == (len(characters), cfg["tokens"], cfg["speaker_dim"])
    assert torch.equal(best["embeddings"], state["best"])
    assert torch.isfinite(best["embeddings"]).all()
    exports = read_jsonl(output / "exports/best/manifest.jsonl")
    assert len(exports) == len(characters)
    assert {r["character_group"] for r in exports} == {r["character_group"] for r in characters}
    for row in exports:
        assert file_sha256(Path(row["path"])) == row["sha256"]
        embedding = load_speaker_inversion_payload(row["path"])["speaker_embedding"]
        assert torch.equal(embedding, best["embeddings"][row["index"]])
        assert row["sae_split"] == characters[row["index"]]["sae_split"]
    for split in ("train", "validation", "test"):
        assert read_jsonl(output / f"exports/best/sae_{split}.jsonl") == [
            r for r in exports if r["sae_split"] == split
        ]
    result = {
        "verified": True,
        "characters": len(characters),
        "updates_per_character": cfg["updates_per_character"],
        "global_steps": state["step"],
        "optimizer_steps_verified": True,
        "native_exports_verified": len(exports),
        "sae_character_splits": dict(Counter(r["sae_split"] for r in exports)),
        "sources": dict(Counter(r["source"] for r in exports)),
        "initial_embedding_selected": sum(r["selected_update"] == 0 for r in exports),
        "validation_improved_characters": sum(
            b["loss"] < a["loss"]
            for a, b in zip(state["initial_metrics"], state["best_metrics"], strict=True)
        ),
        "best_bank_sha256": file_sha256(output / "best.bank.safetensors"),
    }
    atomic_json(output / "bank_verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/speaker_inversion/dataset_v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.verify_only:
        print(json.dumps(verify(output)), flush=True)
        return
    with (output / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = {
            "config": str(args.config.resolve()),
            "dataset": str(args.dataset.resolve()),
            "output": str(output),
        }

        def update(phase, **extra):
            status.update(
                phase=phase, updated_at_utc=datetime.now(timezone.utc).isoformat(), **extra
            )
            atomic_json(output / "pipeline_status.json", status)
            print(json.dumps(status), flush=True)

        base = [
            sys.executable,
            "train_speaker_inversion.py",
            "--config",
            str(args.config.resolve()),
            "--dataset",
            str(args.dataset.resolve()),
            "--output",
            str(output),
        ]
        try:
            train_args = base + ["train"]
            if (output / "trainer_last.pt").exists():
                train_args += ["--resume"]
            phases = [
                ("training", train_args),
                (
                    "evaluating_initial_test",
                    base + ["evaluate", "--weights", "initial", "--split", "test"],
                ),
                (
                    "evaluating_best_test",
                    base + ["evaluate", "--weights", "best", "--split", "test"],
                ),
            ]
            for phase, command in phases:
                update(phase, complete=False)
                with (output / f"{phase}.log").open("a") as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(
                        f"{phase} exited with status {result.returncode}; see {phase}.log"
                    )
            update("verifying")
            result = verify(output)
            evaluations = {
                name: json.loads((output / f"evaluation_{name}_test.json").read_text())
                for name in ("initial", "best")
            }
            for evaluation in evaluations.values():
                assert len(evaluation["characters"]) == result["characters"]
                assert evaluation["split"] == "test"
            result["test_metrics"] = {name: value["macro"] for name, value in evaluations.items()}
            atomic_json(output / "pipeline_result.json", result)
            update("complete", complete=True, result=str(output / "pipeline_result.json"))
        except BaseException as exc:
            update("failed", complete=False, error=str(exc))
            raise


if __name__ == "__main__":
    main()
