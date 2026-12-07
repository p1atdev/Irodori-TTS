"""Repair validation names/history in a finished speaker inversion W&B run."""

from __future__ import annotations

import argparse
import json
from itertools import groupby
from pathlib import Path

import wandb
from wandb_gql import gql

from irodori_tts.palette_io import atomic_json, read_jsonl
from irodori_tts.speaker_logging import (
    VALIDATION_GROUPS,
    configure_wandb_metrics,
    validation_metrics,
    wandb_summary,
)


def repair_records(output, summary):
    records = {}

    def add(step, metrics):
        records.setdefault(step, {"step": step}).update(metrics)

    final_step = summary.get("step", summary.get("steps"))
    for group in VALIDATION_GROUPS:
        if group in summary:
            add(
                0 if group.startswith("initial_") else final_step,
                validation_metrics(group, summary[group]),
            )
    if "best_validation_loss" in summary:
        add(summary["best_step"], {"best_validation_loss": summary["best_validation_loss"]})
    # Recover the bank's selected-checkpoint curve from saved per-character
    # observations, only when all characters have completed an evaluation round.
    if "best_validation_macro" in summary:
        best, updates = {}, {}
        keys = tuple(summary["best_validation_macro"])
        for step, rows in groupby(read_jsonl(output / "validation.jsonl"), key=lambda r: r["step"]):
            for row in rows:
                name = row["character_group"]
                updates[name] = row["updates"]
                if name not in best or row["loss"] < best[name]["loss"]:
                    best[name] = row
            if len(best) == summary["characters"] and len(set(updates.values())) == 1:
                macro = {k: sum(v[k] for v in best.values()) / len(best) for k in keys}
                add(step, validation_metrics("best_validation_macro", macro))
    return [records[step] for step in sorted(records)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    info = json.loads((output / "wandb.json").read_text())
    summary = json.loads((output / "training_summary.json").read_text())
    # The stored URL identifies the entity/project without relying on user defaults.
    entity, project, _, run_id = info["url"].rstrip("/").rsplit("/", 4)[-4:]
    api = wandb.Api(timeout=30)

    def remote_summary():
        # Query only the summary: the SDK's full RunFragment response can retain
        # stale metric values immediately after a repair.
        result = api.client.execute(
            gql("""query SpeakerLoggingSummary($entity: String!, $project: String!, $name: String!) {
                project(name: $project, entityName: $entity) {
                    run(name: $name) { summaryMetrics }
                }
            }"""),
            variable_values={"entity": entity, "project": project, "name": run_id},
        )
        return json.loads(result["project"]["run"]["summaryMetrics"])

    previous = api.run(f"{entity}/{project}/{run_id}")
    if previous.state not in ("finished", "failed") or not summary.get("complete", True):
        raise ValueError("Repair only completed training; never attach a second writer to training")
    before = remote_summary()
    obsolete = [k for k in before if any(k.startswith(g + ".") for g in VALIDATION_GROUPS)]
    already_repaired = before.get("speaker_logging_repaired_v2")
    retired = before.get("speaker_logging_legacy_retired_v2")
    if already_repaired and (
        not obsolete or (retired and all(before[k] is None for k in obsolete))
    ):
        print("Already repaired", info["url"])
        return
    backup = output / "wandb_logging_before_fix.json"
    if not backup.exists():
        atomic_json(
            backup, {"summary": dict(previous.summary), "history_keys": previous.history_keys}
        )
    records = repair_records(output, summary)
    # If a repair was interrupted after uploading history, retry without adding
    # the same observations twice. W&B history itself is append-only.
    appended = list(previous.scan_history(page_size=1000))
    pending = [
        record
        for record in records
        if not any(all(row.get(k) == v for k, v in record.items()) for row in appended)
    ]
    with wandb.init(
        entity=entity, project=project, id=run_id, resume="must", dir=str(output)
    ) as run:
        configure_wandb_metrics(run)
        for record in pending:
            run.log(record)
        run.summary.update(wandb_summary(summary))
        # The server retains old metric names even after a summary deletion.
        # Retire their values and automatic charts while keeping original history.
        for key in obsolete:
            run.define_metric(key, hidden=True, summary="none")
            run.summary[key] = None
        run.summary["speaker_logging_repaired_v2"] = True
        run.summary["speaker_logging_legacy_retired_v2"] = True
    api.flush()
    repaired = api.run(f"{entity}/{project}/{run_id}")
    repaired.summary.update(dict.fromkeys(obsolete))
    remaining = remote_summary()
    if any(remaining.get(key) is not None for key in obsolete):
        raise RuntimeError("Server has not yet applied retirement of legacy metrics")
    atomic_json(
        output / "wandb_logging_repair.json",
        {
            "url": info["url"],
            "retired_summary_keys": obsolete,
            "legacy_keys_hidden": True,
            "appended_history": records,
            "x_axis": "step",
            "original_history_preserved": True,
        },
    )
    print(json.dumps({"url": info["url"], "history_rows_added": len(pending), "retired": obsolete}))


if __name__ == "__main__":
    main()
