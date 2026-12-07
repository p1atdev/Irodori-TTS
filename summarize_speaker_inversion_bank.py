"""Summarize completed speaker-bank runs using saved validation and test observations."""

from __future__ import annotations

import argparse
import html
import json
import os
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from irodori_tts.palette_io import atomic_json, file_sha256, read_jsonl, write_jsonl

METRICS = ("loss", "fm_mse", "duration_huber", "duration_frames_mae")
SOURCE_LABELS = {
    "arknights": "アークナイツ",
    "eroge_v2": "eroge_v2",
    "fgo": "FGO",
    "genshin": "原神",
}


def mean(rows):
    return {key: statistics.mean(r[key] for r in rows) for key in METRICS}


def gain(initial, final):
    return 100 * (1 - final / initial)


def summarize(output):
    identity = json.loads((output / "run.json").read_text())
    cfg = identity["config"]
    training = json.loads((output / "training_summary.json").read_text())
    pipeline = json.loads((output / "pipeline_result.json").read_text())
    assert training["complete"] and pipeline["verified"]
    assert pipeline["best_bank_sha256"] == file_sha256(output / "best.bank.safetensors")
    characters = read_jsonl(output / "characters.jsonl")
    names = {r["character_group"] for r in characters}
    observations = {name: {} for name in names}
    for row in read_jsonl(output / "validation.jsonl"):
        series = observations[row["character_group"]]
        assert row["updates"] not in series, "Duplicate validation observation"
        series[row["updates"]] = row
    expected = sorted(
        {
            *range(0, cfg["updates_per_character"] + 1, cfg["eval_every_updates"]),
            cfg["updates_per_character"],
        }
    )
    assert all(sorted(series) == expected for series in observations.values())
    exports = {r["character_group"]: r for r in read_jsonl(output / "exports/best/manifest.jsonl")}
    evaluations = {
        key: json.loads((output / f"evaluation_{key}_test.json").read_text())
        for key in ("initial", "best")
    }
    test = {
        key: {r["character_group"]: r for r in value["characters"]}
        for key, value in evaluations.items()
    }
    assert set(exports) == set(test["initial"]) == set(test["best"]) == names
    for key, values in test.items():
        assert evaluations[key]["split"] == "test"
        for metric, value in mean(list(values.values())).items():
            assert np.isclose(value, pipeline["test_metrics"][key][metric], rtol=0, atol=1e-12)
    curves, selected = [], {}
    for update in expected:
        current = [observations[name][update] for name in names]
        for row in current:
            name = row["character_group"]
            if name not in selected or row["loss"] < selected[name]["loss"]:
                selected[name] = row
        curves.append(
            {
                "updates": update,
                "validation": mean(current),
                "best_validation": mean(list(selected.values())),
                "by_source": {
                    source: mean(
                        [
                            r
                            for r in current
                            if r["character_group"]
                            in {c["character_group"] for c in characters if c["source"] == source}
                        ]
                    )
                    for source in SOURCE_LABELS
                },
            }
        )
    assert all(selected[name]["updates"] == exports[name]["selected_update"] for name in names)
    per_character = []
    for character in characters:
        name = character["character_group"]
        before, after = test["initial"][name], test["best"][name]
        per_character.append(
            {
                **character,
                "best_update": selected[name]["updates"],
                "initial_validation": {k: observations[name][0][k] for k in METRICS},
                "best_validation": {k: selected[name][k] for k in METRICS},
                "last_validation": {k: observations[name][expected[-1]][k] for k in METRICS},
                "initial_test": {k: before[k] for k in METRICS},
                "best_test": {k: after[k] for k in METRICS},
                "test_fm_gain_percent": gain(before["fm_mse"], after["fm_mse"]),
            }
        )
    sources = {}
    for source in SOURCE_LABELS:
        rows = [r for r in per_character if r["source"] == source]
        before, after = (
            mean([r["initial_test"] for r in rows]),
            mean([r["best_test"] for r in rows]),
        )
        sources[source] = {
            "characters": len(rows),
            "initial_test": before,
            "best_test": after,
            "test_fm_gain_percent": gain(before["fm_mse"], after["fm_mse"]),
            "test_fm_improved_characters": sum(r["test_fm_gain_percent"] > 0 for r in rows),
            "median_best_update": statistics.median(r["best_update"] for r in rows),
        }
    late_gains = []
    final = cfg["updates_per_character"]
    for start in (final // 2, final * 3 // 4):
        if start in expected:
            before = next(r["validation"]["fm_mse"] for r in curves if r["updates"] == start)
            late_gains.append(
                {
                    "from": start,
                    "to": final,
                    "fm_gain_percent": gain(before, curves[-1]["validation"]["fm_mse"]),
                    "improved_characters": sum(
                        v[final]["fm_mse"] < v[start]["fm_mse"] for v in observations.values()
                    ),
                }
            )
    report = {
        "characters": len(characters),
        "updates_per_character": final,
        "global_steps": training["step"],
        "elapsed_hours": training["elapsed_seconds"] / 3600,
        "peak_allocated_gib": training["peak_allocated_gib"],
        "trainable_parameters": training["trainable_parameters"],
        "utterance_splits": {
            split: sum(c["utterance_counts"][split] for c in characters)
            for split in ("train", "validation", "test")
        },
        "initial_validation": curves[0]["validation"],
        "best_validation": curves[-1]["best_validation"],
        "last_validation": curves[-1]["validation"],
        "initial_test": evaluations["initial"]["macro"],
        "best_test": evaluations["best"]["macro"],
        "test_fm_gain_percent": gain(
            evaluations["initial"]["macro"]["fm_mse"], evaluations["best"]["macro"]["fm_mse"]
        ),
        "test_fm_improved_characters": sum(r["test_fm_gain_percent"] > 0 for r in per_character),
        "validation_loss_improved_characters": sum(
            r["best_validation"]["loss"] < r["initial_validation"]["loss"] for r in per_character
        ),
        "best_update_histogram": dict(
            sorted(Counter(r["best_update"] for r in per_character).items())
        ),
        "median_best_update": statistics.median(r["best_update"] for r in per_character),
        "best_at_final_update": sum(r["best_update"] == final for r in per_character),
        "late_gains": late_gains,
        "sources": sources,
        "curves": curves,
        "test_non_improved": [r for r in per_character if r["test_fm_gain_percent"] <= 0],
        "scope": "Equal-weight character means. Test uses held-out utterances of trained speakers. Checkpoints were selected by validation total loss. Fixed evaluation noise/timesteps, one training seed; FM MSE is not a perceptual quality score.",
    }
    atomic_json(output / "results_summary.json", report)
    write_jsonl(output / "results_per_character.jsonl", per_character)
    return report


def render(output, report):
    cache = output / "report_tmp"
    cache.mkdir(exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    rows = report["curves"]
    x = [r["updates"] for r in rows]
    for key, label, style in (
        ("validation", "Current embeddings", "o-"),
        ("best_validation", "Selected best so far", "--"),
    ):
        axes[0].plot(x, [r[key]["fm_mse"] for r in rows], style, markersize=3, label=label)
    axes[0].set(
        title=f"Validation: {report['characters']:,} characters",
        xlabel="Updates per character",
        ylabel="FM MSE (lower is better)",
    )
    axes[0].legend(fontsize=8)
    for source in SOURCE_LABELS:
        n = report["sources"][source]["characters"]
        axes[1].plot(x, [r["by_source"][source]["fm_mse"] for r in rows], label=f"{source} (n={n})")
    axes[1].set(title="Validation by source", xlabel="Updates per character", ylabel="FM MSE")
    axes[1].legend(fontsize=8)
    histogram = report["best_update_histogram"]
    axes[2].bar(list(histogram), list(histogram.values()), width=75, color="#3279ad")
    axes[2].set(
        title="Checkpoint selection by validation loss",
        xlabel="Selected update",
        ylabel="Characters",
    )
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"results_curves.{suffix}", dpi=170)
    plt.close(fig)

    e = html.escape
    blocks = [
        "<!doctype html><html lang='ja'><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>1,160キャラ Speaker Inversion 学習結果</title>",
        "<style>body{font:16px/1.7 system-ui;max-width:1180px;margin:32px auto;padding:0 20px;color:#202530}table{border-collapse:collapse;width:100%}th,td{padding:8px 12px;text-align:right;border-bottom:1px solid #ddd}th:first-child,td:first-child{text-align:left}img,audio{max-width:100%}.samples{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:20px}article{border:1px solid #ddd;border-radius:12px;padding:16px}audio{width:100%}small{color:#59616d}</style>",
        "<h1>1,160キャラ Speaker Inversion 学習結果</h1>",
        f"<p>全{report['characters']:,}キャラ × {report['updates_per_character']:,}更新、全体{report['global_steps']:,}ステップ。学習時間{report['elapsed_hours']:.2f}時間、PyTorch最大割当VRAM {report['peak_allocated_gib']:.2f} GiB。本体を固定し、キャラごとの8 × 768埋め込みだけを学習。</p>",
        f"<p>学習発話{report['utterance_splits']['train']:,}件、validation/test各{report['utterance_splits']['test']:,}件。全キャラでvalidation lossが改善。test FM MSEは{report['initial_test']['fm_mse']:.5f} → {report['best_test']['fm_mse']:.5f}（{report['test_fm_gain_percent']:.2f}%低下）。{report['test_fm_improved_characters']:,}/{report['characters']:,}キャラでtest FM MSEが改善。</p>",
        "<p>平均はキャラを等重みで集計。testは学習済み話者の未使用発話であり、未知話者の評価ではありません。FM MSEは聴感上の音質スコアではありません。bestはvalidationの総損失で選択しています。</p>",
        "<h2>収束</h2><img src='results_curves.png' alt='全体・ソース別validation曲線とbest更新回数の分布'>",
    ]
    for row in report["late_gains"]:
        blocks.append(
            f"<p>{row['from']:,} → {row['to']:,}更新の平均validation FM MSE改善は{row['fm_gain_percent']:.3f}%。</p>"
        )
    blocks.append(
        f"<p>best更新回数の中央値は{report['median_best_update']:,.0f}。最終更新がbestのキャラは{report['best_at_final_update']:,}人。全体の改善は小さくなっていますが、全キャラの完全な収束は断定しません。</p>"
    )
    blocks.append(
        "<h2>ソース別test評価</h2><table><tr><th>ソース</th><th>キャラ数</th><th>初期FM MSE</th><th>学習後FM MSE</th><th>低下率</th><th>改善キャラ数</th></tr>"
    )
    for source, row in report["sources"].items():
        blocks.append(
            f"<tr><td>{e(SOURCE_LABELS[source])}</td><td>{row['characters']}</td><td>{row['initial_test']['fm_mse']:.5f}</td><td>{row['best_test']['fm_mse']:.5f}</td><td>{row['test_fm_gain_percent']:.2f}%</td><td>{row['test_fm_improved_characters']}/{row['characters']}</td></tr>"
        )
    blocks.append(
        "</table><p>データ特性が異なるため、ソース間の絶対損失をそのまま音質の優劣とは解釈できません。</p>"
    )
    if report["test_non_improved"]:
        blocks.append("<details><summary>test FM MSEが改善しなかったキャラ</summary><ul>")
        for row in report["test_non_improved"]:
            blocks.append(
                f"<li>{e(row['character_group'])}: {-row['test_fm_gain_percent']:.3f}%増加</li>"
            )
        blocks.append("</ul></details>")
    samples = output / "samples_by_dataset/manifest.jsonl"
    if samples.exists():
        rows = read_jsonl(samples)
        blocks.extend(
            [
                "<h2>生成音声</h2>",
                f"<p>{e(rows[0]['text'])}</p>",
                "<p>全て学習済み埋め込みからの生成音声。参照音声・captionなし、共通seed、32生成ステップ、CFG 3、長さはモデル予測。文は学習データに含まれていません。4キャラは前回と共通、4キャラは今回追加したキャラです。個別のtest結果や試聴結果で選別していません。</p><div class='samples'>",
            ]
        )
        for row in rows:
            assert file_sha256(Path(row["path"])) == row["sha256"]
            blocks.append(
                f"<article><h3>{e(row['label'])}</h3><p>best: {row['selected_update']:,}更新・{row['seconds']:.2f}秒</p><audio controls preload='none' src='samples_by_dataset/{e(Path(row['path']).name)}'></audio>"
            )
            previous = (
                output.parent / "006_16char_2000_20261106/samples_by_dataset" / row["filename"]
            )
            if row.get("in_previous_16_character_trial") and previous.exists():
                blocks.append(
                    f"<details><summary>前回の16キャラ実験と比較</summary><audio controls preload='none' src='{e(os.path.relpath(previous, output))}'></audio><small>同じ文章・seed・生成設定。学習時のバッチ順序は異なります。</small></details>"
                )
            blocks.append("</article>")
        blocks.append("</div>")
    blocks.append(
        "<p><a href='results_summary.json'>集計JSON</a> · <a href='results_per_character.jsonl'>全キャラの評価</a> · <a href='exports/best/manifest.jsonl'>学習済み埋め込み一覧</a></p></html>"
    )
    (output / "report.html").write_text("\n".join(blocks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    output = args.run.resolve()
    report = summarize(output)
    render(output, report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("curves", "test_non_improved")},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
