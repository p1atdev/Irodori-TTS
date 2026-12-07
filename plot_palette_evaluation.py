"""Render standalone figures for a completed evaluate_palette.py report."""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads((args.output / "metrics.json").read_text())
    run = Path(report["run"])
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
    for ax, stage, metric in zip(
        axes, ("resampler", "sae"), ("velocity_mse", "reconstruction_mse"), strict=True
    ):
        rows = [
            json.loads(line) for line in (run / stage / "metrics.jsonl").read_text().splitlines()
        ]
        train = [r for r in rows if "train/" + metric in r]
        valid = [r for r in rows if "validation/" + metric in r]
        values = [r["train/" + metric] for r in train]
        smooth = [np.mean(values[max(0, i - 19) : i + 1]) for i in range(len(values))]
        ax.plot(
            [r["step"] for r in train],
            smooth,
            color="#94a3b8",
            label="Train (20 logged batches, rolling)",
        )
        ax.plot(
            [r["step"] for r in valid],
            [r["validation/" + metric] for r in valid],
            color="#2563eb",
            label="Validation (fixed subset)",
        )
        if stage == "resampler":
            best = min(valid, key=lambda r: r["validation/" + metric])
            ax.axvline(best["step"], ls=":", color="#2563eb", alpha=0.7)
            ax.annotate(
                f"Best: {best['step']:,} steps",
                (best["step"], best["validation/" + metric]),
                xytext=(10, 20),
                textcoords="offset points",
            )
        else:
            ax.set_yscale("log")
        ax.set(
            title=f"{stage.title()}: {metric.replace('_', ' ')}",
            xlabel="Optimizer step",
            ylabel="MSE",
        )
        ax.grid(alpha=0.18)
        ax.legend(fontsize=8, loc="best")
    fig.savefig(args.output / "learning_curves.png", dpi=180)
    fig.savefig(args.output / "learning_curves.svg")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
    labels = ["Train\nn=960", "Validation\nn=120", "Test\nn=120"]
    rates = [
        100 * report["splits"][s]["variance_recovered_train_mean"]
        for s in ("train", "validation", "test")
    ]
    bars = axes[0].bar(labels, rates, color=["#94a3b8", "#2563eb", "#0f766e"], width=0.6)
    axes[0].bar_label(bars, fmt="%.1f%%", padding=4)
    axes[0].set(
        title="SAE reconstruction", ylabel="Variance recovered vs. train mean (%)", ylim=(0, 112)
    )
    with (args.output / "feature_usage.csv").open() as handle:
        counts = np.array([int(row["all"]) for row in csv.DictReader(handle)])
    bins = [
        int((counts == 0).sum()),
        int((counts == 1).sum()),
        int(((counts >= 2) & (counts <= 4)).sum()),
        int(((counts >= 5) & (counts <= 19)).sum()),
        int((counts >= 20).sum()),
    ]
    bars = axes[1].bar(
        ["0", "1", "2–4", "5–19", "20+"],
        bins,
        color=["#dc2626", "#d97706", "#d97706", "#0f766e", "#0f766e"],
    )
    axes[1].bar_label(bars, fmt="%d", padding=3)
    axes[1].set(
        title="Final feature usage (1,200 clips)",
        xlabel="Clips activating a feature",
        ylabel="Number of features",
        ylim=(0, max(bins) * 1.2),
    )
    keys = ["seen_characters", "unseen_characters"]
    pos = [100 * report["same_character"][s]["shared_fraction"]["mean"] for s in keys]
    neg = [100 * report["same_character"][s]["negative_shared_fraction"]["mean"] for s in keys]
    ticks = [
        f"{'Seen' if s.startswith('seen') else 'Unseen'} characters\nn={report['same_character'][s]['characters']}"
        for s in keys
    ]
    a = axes[2].bar(
        np.arange(2) - 0.19,
        pos,
        width=0.36,
        color="#0f766e",
        label="Same character, different utterance",
    )
    b = axes[2].bar(
        np.arange(2) + 0.19,
        neg,
        width=0.36,
        color="#94a3b8",
        label="Other character, matched source/split",
    )
    axes[2].bar_label(a, fmt="%.1f%%", padding=3)
    axes[2].bar_label(b, fmt="%.1f%%", padding=3)
    axes[2].set(
        xticks=np.arange(2),
        xticklabels=ticks,
        title="Overlap of active features",
        ylabel=f"Shared fraction of {report.get('sae_config', {}).get('k', 64)} features (%)",
        ylim=(0, 100),
    )
    axes[2].legend(fontsize=8, loc="upper left")
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)
    fig.savefig(args.output / "sae_summary.png", dpi=180)
    fig.savefig(args.output / "sae_summary.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
