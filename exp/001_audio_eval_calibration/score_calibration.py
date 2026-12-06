"""Grade blind audio judgments against the hidden ground-truth answer key."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANSWER_KEY = ROOT / "artifacts/answer_key.json"
JUDGMENTS = ROOT / "blind_judgments.json"
REPORT = ROOT / "calibration_results.json"


def main() -> None:
    answers = {row["pair_id"]: row for row in json.loads(ANSWER_KEY.read_text())}
    judgments = {row["pair_id"]: row for row in json.loads(JUDGMENTS.read_text())}
    if set(answers) != set(judgments):
        raise ValueError("Judgment pair IDs do not match answer key")

    rows = []
    correct = 0
    by_difficulty: dict[str, list[bool]] = {}
    for pid in sorted(answers):
        ans = answers[pid]
        jud = judgments[pid]
        is_correct = bool(jud["predicted_same"]) == bool(ans["same_character"])
        correct += int(is_correct)
        by_difficulty.setdefault(ans["difficulty"], []).append(is_correct)
        rows.append(
            {
                "pair_id": pid,
                "ground_truth_same": ans["same_character"],
                "predicted_same": bool(jud["predicted_same"]),
                "correct": is_correct,
                "confidence": jud.get("confidence"),
                "difficulty": ans["difficulty"],
                "char_a": ans["char_a"],
                "char_b": ans["char_b"],
                "f0_a_hz": ans["f0_a_hz"],
                "f0_b_hz": ans["f0_b_hz"],
                "notes": jud.get("notes", ""),
            }
        )

    summary = {
        "total_pairs": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "by_difficulty": {
            k: {"correct": sum(v), "total": len(v), "accuracy": sum(v) / len(v)}
            for k, v in sorted(by_difficulty.items())
        },
        "details": rows,
    }
    REPORT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
