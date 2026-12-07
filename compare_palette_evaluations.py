"""Compare the baseline and AuxK SAE evaluations on identical reference clips."""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".cache/matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file

from irodori_tts.palette_io import atomic_json, read_jsonl


def paired_interval(values):
    values = np.asarray(values, dtype=float)
    draws = np.random.default_rng(20261106).choice(values, size=(10000, len(values))).mean(1)
    return {
        "n": len(values),
        "mean": float(values.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    directories = [args.baseline, args.candidate]
    reports = [json.loads((p / "metrics.json").read_text()) for p in directories]
    left, right = reports
    for key in ("feature_cache_key", "resampler_sha256", "base_sha256", "sae_step"):
        assert left[key] == right[key], f"Comparison identity mismatch: {key}"
    for file in ("evaluation_tensors.safetensors", "alternate_tensors.safetensors"):
        a, b = [load_file(str(p / file))["tokens"] for p in directories]
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    samples = [read_jsonl(p / "samples.jsonl") for p in directories]
    pairs = [read_jsonl(p / "character_pairs.jsonl") for p in directories]
    assert [r["sample_id"] for r in samples[0]] == [r["sample_id"] for r in samples[1]]
    assert [(r["anchor_id"], r["alternate_id"]) for r in pairs[0]] == [
        (r["anchor_id"], r["alternate_id"]) for r in pairs[1]
    ]
    # A repeated Resampler control also checks downstream noise and data alignment.
    assert left["downstream"]["resampler"] == right["downstream"]["resampler"]
    assert left["downstream"]["noise_seeds"] == right["downstream"]["noise_seeds"]
    intervals = {}
    for split in ("train", "validation", "test"):
        intervals[split + "_mse_delta"] = paired_interval(
            [b["mse"] - a["mse"] for a, b in zip(*samples, strict=True) if a["split"] == split]
        )
    for label in ("all", "seen_characters", "unseen_characters"):
        selected = [
            (a, b)
            for a, b in zip(*pairs, strict=True)
            if label == "all" or (a["split"] == "train") == (label == "seen_characters")
        ]
        intervals[label + "_shared_fraction_delta"] = paired_interval(
            [b["shared_fraction"] - a["shared_fraction"] for a, b in selected]
        )
        intervals[label + "_overlap_lift_delta"] = paired_interval(
            [
                (b["shared_fraction"] - b["negative_shared_fraction"])
                - (a["shared_fraction"] - a["negative_shared_fraction"])
                for a, b in selected
            ]
        )
    log_paths = [Path(left["run"]) / "sae/metrics.jsonl", Path(right["run"]) / "metrics.jsonl"]
    logs = [read_jsonl(p) for p in log_paths]
    training = []
    for records in logs:
        train = [r for r in records if "train/loss" in r]
        valid = [r for r in records if "validation/loss" in r]
        training.append(
            {
                "last_train": train[-1],
                "last_validation": valid[-1],
                "best_validation_reconstruction": min(
                    valid, key=lambda r: r["validation/reconstruction_mse"]
                ),
            }
        )
    tail = [r for r in logs[1] if r["step"] > 4500 and "train/auxk_l0" in r]
    diagnostics = json.loads((args.candidate / "auxk_diagnostics.json").read_text())
    summary = {
        "evaluated_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "baseline": str(args.baseline.resolve()),
        "candidate": str(args.candidate.resolve()),
        "comparison_verified": {
            "same_reference_tokens_exact": True,
            "same_alternate_tokens_exact": True,
            "same_sample_ids_and_character_pairs": True,
            "same_resampler_downstream_control": True,
            "sae_step": 5000,
        },
        "paired_bootstrap": intervals,
        "training": training,
        "last_500_steps_logged_auxk_l0_mean": float(np.mean([r["train/auxk_l0"] for r in tail])),
        "auxk_diagnostics": diagnostics,
        "limitations": "One training seed; paired clip bootstrap is not training-seed uncertainty. Token reconstruction and RF errors are not listening quality.",
    }
    atomic_json(args.candidate / "comparison.json", summary)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    colors, labels = ["#64748b", "#2563eb"], ["001: baseline", "002: AuxK"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
    for j, report in enumerate(reports):
        rates = [
            100 * report["splits"][s]["variance_recovered_train_mean"]
            for s in ("train", "validation", "test")
        ]
        bars = axes[0].bar(
            np.arange(3) + (j - 0.5) * 0.38, rates, width=0.36, color=colors[j], label=labels[j]
        )
        axes[0].bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        rates = [100 * report["splits"][s]["unused_fraction"] for s in ("train", "all")]
        bars = axes[1].bar(np.arange(2) + (j - 0.5) * 0.38, rates, width=0.36, color=colors[j])
        axes[1].bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        rates = [
            100 * report["same_character"][s]["shared_fraction"]["mean"]
            for s in ("seen_characters", "unseen_characters")
        ]
        bars = axes[2].bar(np.arange(2) + (j - 0.5) * 0.38, rates, width=0.36, color=colors[j])
        axes[2].bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    axes[0].set(
        title="Token reconstruction",
        ylabel="Variance recovered (%)",
        xticks=np.arange(3),
        xticklabels=["Train\n960 clips", "Validation\n120 clips", "Test\n120 clips"],
        ylim=(0, 115),
    )
    axes[1].set(
        title="Inactive features at final weights",
        ylabel="Zero activations in corpus (%)",
        xticks=np.arange(2),
        xticklabels=["Train\n960 clips", "All\n1,200 clips"],
        ylim=(0, 55),
    )
    axes[2].set(
        title="Same character, different utterance",
        ylabel="Shared fraction of 64 features (%)",
        xticks=np.arange(2),
        xticklabels=["Seen characters\n129 pairs", "Unseen characters\n34 pairs"],
        ylim=(0, 60),
    )
    axes[0].legend(loc="upper right", fontsize=9)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)
    for extension in ("png", "svg"):
        fig.savefig(args.candidate / f"comparison.{extension}", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    for j, records in enumerate(logs):
        valid = [r for r in records if "validation/reconstruction_mse" in r]
        axes[0].plot(
            [r["step"] for r in valid],
            [r["validation/reconstruction_mse"] for r in valid],
            color=colors[j],
            label=labels[j],
        )
    axes[0].set(
        title="Validation reconstruction",
        xlabel="Optimizer step",
        ylabel="MSE",
        xlim=(1000, 5000),
        ylim=(0.104, 0.125),
    )
    axes[0].legend(fontsize=9)
    train = [r for r in logs[1] if "train/auxk_l0" in r]
    axes[1].plot(
        [r["step"] for r in train],
        [100 * r["train/recent_dead_feature_fraction"] for r in train],
        color=colors[1],
    )
    axes[1].set(
        title="002: recently inactive features",
        xlabel="Optimizer step",
        ylabel="No main activation in 1,920 references (%)",
        ylim=(0, 50),
    )
    axes[2].plot([r["step"] for r in train], [r["train/auxk_l0"] for r in train], color=colors[1])
    axes[2].set(
        title="002: positive auxiliary activations",
        xlabel="Optimizer step",
        ylabel="Mean active AuxK features per reference",
        ylim=(0, 550),
    )
    for ax in axes:
        ax.grid(alpha=0.18)
    for extension in ("png", "svg"):
        fig.savefig(args.candidate / f"comparison_curves.{extension}", dpi=170)
    plt.close(fig)

    table_rows = []

    def row(title, values):
        table_rows.append(
            "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in [title, *values]) + "</tr>"
        )

    for split, title in (
        ("train", "学習参照960件の再構成率"),
        ("validation", "Validation 120件の再構成率"),
        ("test", "未知キャラTest 120件の再構成率"),
    ):
        row(
            title,
            [f"{r['splits'][split]['variance_recovered_train_mean'] * 100:.2f}%" for r in reports],
        )
    row(
        "全1,200参照で未使用の特徴",
        [
            f"{r['splits']['all']['unused_features']:,} / 16,384 ({r['splits']['all']['unused_fraction'] * 100:.2f}%)"
            for r in reports
        ],
    )
    row(
        "別発話163件を追加しても未使用の特徴",
        [f"{r['unused_including_alternates']:,} / 16,384" for r in reports],
    )
    for key, title in (
        ("all", "同キャラ別発話の特徴一致率・全163組"),
        ("seen_characters", "同キャラ別発話の特徴一致率・既知129組"),
        ("unseen_characters", "同キャラ別発話の特徴一致率・未知34組"),
    ):
        row(
            title,
            [f"{r['same_character'][key]['shared_fraction']['mean'] * 100:.2f}%" for r in reports],
        )
    row(
        "別キャラとの一致率・source/splitを揃えた対照",
        [
            f"{r['same_character']['all']['negative_shared_fraction']['mean'] * 100:.2f}%"
            for r in reports
        ],
    )
    for key, title in (
        ("seen_characters", "既知キャラの未学習発話129件・再構成率"),
        ("unseen_characters", "未知キャラの別発話34件・再構成率"),
    ):
        row(
            title,
            [
                f"{r['alternate_reconstruction'][key]['variance_recovered_train_mean'] * 100:.2f}%"
                for r in reports
            ],
        )
    row(
        "RF速度場の相対MSE・直接参照との比較",
        [f"{r['downstream']['sae_pipeline']['velocity_nmse'] * 100:.3f}%" for r in reports],
    )
    row(
        "予測発話長の平均絶対相対誤差・直接参照との比較",
        [
            f"{r['downstream']['sae_pipeline']['duration_relative_error']['mean'] * 100:.2f}%"
            for r in reports
        ],
    )
    row(
        "学習ループ時間（最終保存・終了処理を除く）",
        [f"{r['last_train']['elapsed_seconds'] / 60:.2f}分" for r in training],
    )
    row(
        "最大PyTorch割り当てVRAM", [f"{r['last_train']['peak_vram_gib']:.2f} GiB" for r in training]
    )

    def embedded(name, alt):
        data = base64.b64encode((args.candidate / name).read_bytes()).decode()
        return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{data}">'

    interval = intervals["test_mse_delta"]
    delta_ci = " ～ ".join(f"{v:+.5f}" for v in interval["ci95"])
    document = f"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>002 SAE AuxK 評価</title><style>body{{font-family:system-ui,sans-serif;line-height:1.8;color:#172033;max-width:1160px;margin:40px auto;padding:0 24px}}h1{{font-size:28px}}h2{{margin-top:32px;font-size:21px}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{text-align:left;padding:9px 12px;border-bottom:1px solid #dce1e8}}th{{background:#eef2f6}}img{{width:100%;height:auto;margin:22px 0}}a{{color:#1d4ed8}}code{{overflow-wrap:anywhere}}</style><body>
<h1>002 SAE AuxK：前回との比較</h1><p>評価日時：{summary["evaluated_at"]}。両方とも5,000 stepの最終重みで評価。</p>
<p><strong>今回のAuxKは、未使用特徴を減らす目的には届かなかった。訓練参照の再構成は改善したが、未知キャラの再構成はほぼ横ばいで、最終重みの未使用特徴は増加した。</strong></p>
<p>前回と同じResampler、960件の学習参照、seed、batch 16、k=64、RAdamScheduleFree・学習率2e-4を使用。SAEは初期化から学習。変更はAuxK（係数1/32、最大512特徴、未使用期間1,920参照）。全1,200参照と別発話163件の入力トークン・サンプル順序が完全一致することを確認した。</p>
{embedded("comparison.png", "前回とAuxKの再構成率、未使用率、同キャラ一致率の比較")}
<table><thead><tr><th>指標</th><th>001_sae：補助なし</th><th>002_sae_auxk</th></tr></thead><tbody>{"".join(table_rows)}</tbody></table>
<p>再構成率は <code>1 − Σ(再構成 − 入力)² / Σ(入力 − 学習split平均)²</code>。音声の正解率ではない。未使用は各評価集合で正の活性が0回だった特徴であり、あらゆる音声で使われないと断定する指標ではない。通常の活性数は全参照で64のまま。</p>
<h2>AuxKで何が起きたか</h2>
<p>通常のTopKで直近1,920参照に使われなかった特徴は、学習終了時に6,755個（41.23%）。全履歴で一度も使われなかった特徴は304個（1.86%）で、この2つは異なる指標。最終推論重みを全1,200参照に適用すると未使用は6,762個（41.27%）になった。</p>
<p>補助側で正に活性化する特徴は中盤まで参照あたり512個だったが、最後500 stepの記録平均は{summary["last_500_steps_logged_auxk_l0_mean"]:.2f}個に低下した。保存済みoptimizerから学習時の重みを復元して960件すべてを調べても平均{diagnostics["train_iterate_bf16_all_960"]["auxk_l0_mean"]:.2f}個で、757件では0個。直近未使用6,755特徴のうち5,470特徴は、全学習参照でReLU前の値が非正だった。</p>
<p>ScheduleFreeの推論用重みでは、未使用6,762特徴のうち6,744特徴に正の値が出る参照はあるが、通常のTopKに選ばれる強さに届いていない。補助経路で残差を学ぶことが、通常のTopKへの復帰につながっていない。訓練参照の残差が小さくなるにつれて補助側の出力も小さくする方向に適応した可能性があるが、これは観測に基づく解釈で、原因の切り分けには追加比較が必要。</p>
{embedded("comparison_curves.png", "Validation再構成誤差、直近未使用率、AuxKの正の活性数の推移")}
<h2>汎化と同キャラの一致度</h2>
<p>未知キャラTestの再構成MSEは{left["splits"]["test"]["mse"]:.6f} → {right["splits"]["test"]["mse"]:.6f}。120件で対応を揃えたbootstrapのMSE差（002−001）の95%区間は{delta_ci}で、0を含む。今回は1 seedずつの実験であり、学習seedによるばらつきは評価していない。</p>
<p>同キャラ別発話で共有する特徴は平均27.44 → 28.58 / 64個。別キャラでも一致率は10.03% → 10.35%と少し増加した。同キャラの安定性はわずかに改善したが、特徴が声質・速度・感情へ分離できたことを示す評価ではない。未知キャラの別発話34件では再構成率が60.47% → 59.92%に低下しており、全般的な汎化改善とは言えない。</p>
<p>Validation再構成MSEの最良値は001が2,200 stepの0.107934、002が3,500 stepの0.106909。002はその後5,000 stepで0.108908まで悪化した。保存済みは最終checkpointのみで、3,500 stepの重みは残っていない。音声を生成しての聴感比較は今回未実施。</p>
<p>結果からは、長く回すだけで未使用特徴が減るとは期待しづらい。次の比較では通常TopKへの復帰を直接確認し、未使用判定の猶予や再活性化方法、validation最良重みの保存を見直す余地がある。</p>
<p><a href="https://wandb.ai/p1atdev/irodori-palette/runs/idwc025q">001_sae</a> ／ <a href="https://wandb.ai/p1atdev/irodori-palette/runs/a41jcikt">002_sae_auxk</a> ／ <a href="metrics.json">評価値JSON</a> ／ <a href="comparison.json">比較・信頼区間JSON</a> ／ <a href="auxk_diagnostics.json">AuxK診断JSON</a></p>
</body></html>"""
    (args.candidate / "report.html").write_text(document)
    print(
        json.dumps(
            {"report": str(args.candidate / "report.html"), "paired_intervals": intervals}, indent=2
        )
    )


if __name__ == "__main__":
    main()
