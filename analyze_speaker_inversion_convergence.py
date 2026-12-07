"""Evaluate saved speaker-bank milestones and produce convergence/listening artifacts."""

from __future__ import annotations

import argparse
import gc
import html
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from irodori_tts.palette_io import atomic_json, file_sha256, read_jsonl, write_jsonl
from irodori_tts.speaker_bank_training import SpeakerDataset, evaluate_character
from irodori_tts.speaker_inversion import SPEAKER_EMBEDDING_KEY, save_speaker_inversion_safetensors
from train_speaker_inversion import load_bank, load_teacher, mean_metrics

MILESTONES = (0, 500, 1000, 1500, 2000)


def snapshot_directory(output, updates):
    directory = output / "snapshots" / f"updates_{updates:05d}"
    manifest = json.loads((directory / "snapshot.json").read_text())
    assert manifest["updates"] == updates
    for name, expected in manifest["sha256"].items():
        assert file_sha256(directory / name) == expected, name
    return directory


def curves(output):
    rows = read_jsonl(output / "validation.jsonl")
    characters = read_jsonl(output / "characters.jsonl")
    by_update = defaultdict(list)
    by_character = defaultdict(list)
    for row in rows:
        by_update[row["updates"]].append(row)
        by_character[row["character_group"]].append(row)
    expected = set(range(0, 2001, 100))
    assert set(by_update) == expected
    assert all(len(values) == len(characters) for values in by_update.values())
    assert all(
        len({r["updates"] for r in values}) == len(values) for values in by_character.values()
    )
    metrics = ("loss", "fm_mse", "duration_huber", "duration_frames_mae")
    aggregate = [
        {"updates": update, **mean_metrics([{k: r[k] for k in metrics} for r in by_update[update]])}
        for update in sorted(by_update)
    ]
    per_character = []
    for character in characters:
        series = sorted(by_character[character["character_group"]], key=lambda r: r["updates"])
        lookup = {r["updates"]: r for r in series}
        best = min(series, key=lambda r: r["loss"])
        per_character.append(
            {
                **character,
                "best_validation_update": best["updates"],
                "milestones": {str(n): {k: lookup[n][k] for k in metrics} for n in MILESTONES},
                "fm_gain_1000_to_2000_percent": 100
                * (1 - lookup[2000]["fm_mse"] / lookup[1000]["fm_mse"]),
                "fm_gain_1500_to_2000_percent": 100
                * (1 - lookup[2000]["fm_mse"] / lookup[1500]["fm_mse"]),
            }
        )
    aggregate_map = {r["updates"]: r for r in aggregate}
    report = {
        "characters": len(characters),
        "aggregate": aggregate,
        "fm_gain_0_to_2000_percent": 100
        * (1 - aggregate_map[2000]["fm_mse"] / aggregate_map[0]["fm_mse"]),
        "fm_gain_1000_to_2000_percent": 100
        * (1 - aggregate_map[2000]["fm_mse"] / aggregate_map[1000]["fm_mse"]),
        "fm_gain_1500_to_2000_percent": 100
        * (1 - aggregate_map[2000]["fm_mse"] / aggregate_map[1500]["fm_mse"]),
        "characters_improved_1000_to_2000": sum(
            r["fm_gain_1000_to_2000_percent"] > 0 for r in per_character
        ),
        "characters_best_after_1000": sum(
            r["best_validation_update"] > 1000 for r in per_character
        ),
        "per_character": per_character,
        "scope": "Fixed validation noise and timesteps; macro average over 16 selected SAE-train characters. One training seed. Not a perceptual or population-wide convergence guarantee.",
    }
    atomic_json(output / "convergence.json", report)
    write_jsonl(output / "convergence_characters.jsonl", per_character)
    return report


@torch.no_grad()
def evaluate_milestones(output, dataset, cfg):
    base = load_teacher(dataset, cfg, "cuda")
    records = []
    for update in MILESTONES:
        payload = load_bank(snapshot_directory(output, update), dataset, "last")
        for split in ("train", "validation"):
            values = []
            for i, character in enumerate(dataset.characters):
                metrics = evaluate_character(base, dataset, i, payload["embeddings"][i], cfg, split)
                values.append({**character, **metrics})
            keys = ("loss", "fm_mse", "duration_huber", "duration_frames_mae")
            records.append(
                {
                    "updates": update,
                    "split": split,
                    "macro": mean_metrics([{k: v[k] for k in keys} for v in values]),
                    "characters": values,
                }
            )
            print(
                json.dumps(
                    {
                        "stage": "milestone_evaluation",
                        "updates": update,
                        "split": split,
                        "macro": records[-1]["macro"],
                    }
                ),
                flush=True,
            )
    # Test is evaluated only at the final, validation-selected bank and initial
    # baseline. It does not determine the recommended update count.
    test = []
    for weights in ("initial", "best"):
        payload = load_bank(output, dataset, weights)
        values = []
        for i, character in enumerate(dataset.characters):
            embedding = (
                payload["initial_embedding"] if weights == "initial" else payload["embeddings"][i]
            )
            values.append(
                {**character, **evaluate_character(base, dataset, i, embedding, cfg, "test")}
            )
        test.append(
            {
                "weights": weights,
                "split": "test",
                "macro": mean_metrics([{k: v[k] for k in keys} for v in values]),
                "characters": values,
            }
        )
    atomic_json(output / "milestone_evaluation.json", {"milestones": records, "test": test})
    del base
    gc.collect()
    torch.cuda.empty_cache()
    return records


def plots(output, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    aggregate = report["aggregate"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    x = [r["updates"] for r in aggregate]
    axes[0].plot(
        x,
        [r["fm_mse"] for r in aggregate],
        "o-",
        color="#176ba0",
        label="Validation (16-character mean)",
    )
    evaluation = output / "milestone_evaluation.json"
    if evaluation.exists():
        values = json.loads(evaluation.read_text())["milestones"]
        train = [r for r in values if r["split"] == "train"]
        axes[0].plot(
            [r["updates"] for r in train],
            [r["macro"]["fm_mse"] for r in train],
            "s--",
            color="#cf7a17",
            label="Train (fixed-noise evaluation)",
        )
    axes[0].set(
        xlabel="Updates per character",
        ylabel="Flow-matching MSE",
        title="Real-audio loss; lower is better",
    )
    axes[0].legend(fontsize=8)
    source_colors = {
        "eroge_v2": "#9267b0",
        "arknights": "#167c80",
        "fgo": "#cf7a17",
        "genshin": "#4d75bc",
    }
    raw = read_jsonl(output / "validation.jsonl")
    for source, color in source_colors.items():
        names = {r["character_group"] for r in report["per_character"] if r["source"] == source}
        values = [
            np.mean(
                [r["fm_mse"] for r in raw if r["updates"] == n and r["character_group"] in names]
            )
            for n in x
        ]
        axes[1].plot(x, values, "o-", color=color, label=source)
    axes[1].set(
        xlabel="Updates per character",
        ylabel="Validation FM MSE",
        title="Four characters per source",
    )
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(output / "convergence.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(4, 4, figsize=(14, 10), constrained_layout=True)
    labels = {}
    for ax, character in zip(axes.flat, report["per_character"], strict=True):
        values = sorted(
            (r for r in raw if r["character_group"] == character["character_group"]),
            key=lambda r: r["updates"],
        )
        label = f"C{character['index'] + 1:02d} / {character['source']}"
        labels[label] = character["character_group"]
        ax.plot(
            [r["updates"] for r in values],
            [r["fm_mse"] for r in values],
            color=source_colors[character["source"]],
        )
        ax.axvline(character["best_validation_update"], color="#777777", linestyle=":", linewidth=1)
        ax.set(title=label, xlabel="Updates", ylabel="Validation FM MSE")
        ax.grid(alpha=0.2)
    fig.savefig(output / "convergence_per_character.png", dpi=150)
    plt.close(fig)
    atomic_json(output / "plot_labels.json", labels)


@torch.no_grad()
def listening_samples(output, dataset, cfg):
    import soundfile as sf

    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

    assets = dataset.pointer["identity"]["assets"]
    runtime = InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=assets["base"]["path"],
            model_device="cuda",
            model_precision="bf16",
            codec_repo=assets["codec"]["path"],
            codec_device="cuda",
            codec_precision="fp32",
            split_rare_tokens=False,
        )
    )
    # Fixed before inspecting losses: one middle-count character per source,
    # with Amiya retained as the earlier listening reference.
    selected = json.loads((output / "selection.json").read_text())["characters"]
    names = [
        selected[1]["character_group"],
        "arknights:arknights:amiya",
        selected[9]["character_group"],
        selected[13]["character_group"],
    ]
    text = "今日はよく晴れていますね。準備ができたら、一緒に出かけましょう。"
    assert text not in {r["text"] for r in dataset.rows}
    directory = output / "listening"
    directory.mkdir(exist_ok=True)
    records = []
    for index, name in enumerate(names):
        char_index = dataset.name_to_index[name]
        for update in (0, 500, 1000, 2000):
            payload = load_bank(snapshot_directory(output, update), dataset, "last")
            embed = directory / f"character_{index}_updates_{update:04d}.speaker.safetensors"
            save_speaker_inversion_safetensors(
                embed, {SPEAKER_EMBEDDING_KEY: payload["embeddings"][char_index]}
            )
            result = runtime.synthesize(
                SamplingRequest(
                    text=text,
                    ref_embed=str(embed),
                    seconds=7.0,
                    num_steps=32,
                    cfg_guidance_mode="joint",
                    cfg_scale_text=3.0,
                    cfg_scale_caption=3.0,
                    cfg_scale_speaker=3.0,
                    cfg_min_t=0.0,
                    cfg_max_t=1.0,
                    seed=cfg["seed"] + index,
                    trim_tail=False,
                )
            )
            wave = result.audio.detach().float().cpu().numpy().reshape(-1)
            assert np.isfinite(wave).all() and np.sqrt(np.mean(wave**2)) > 1e-6
            path = directory / f"character_{index}_updates_{update:04d}.wav"
            sf.write(path, wave, result.sample_rate, subtype="FLOAT")
            records.append(
                {
                    "character_group": name,
                    "updates": update,
                    "text": text,
                    "caption": "",
                    "path": str(path),
                    "seed": result.used_seed,
                    "seconds": len(wave) / result.sample_rate,
                    "peak": float(np.abs(wave).max()),
                    "rms": float(np.sqrt(np.mean(wave**2))),
                    "sha256": file_sha256(path),
                }
            )
            print(
                json.dumps(
                    {"stage": "listening", "character": name, "updates": update}, ensure_ascii=False
                ),
                flush=True,
            )
    write_jsonl(directory / "manifest.jsonl", records)
    blocks = [
        "<!doctype html><html lang='ja'><meta charset='utf-8'><title>Speaker inversion comparison</title>",
        "<style>body{font-family:system-ui;margin:32px;max-width:1100px}td,th{padding:12px;border-bottom:1px solid #ddd}audio{width:230px}table{border-collapse:collapse}</style>",
        "<h1>Speaker Inversion：更新数による比較</h1>",
        f"<p>{html.escape(text)}</p><p>未学習テキスト。同じキャラではseed・長さ7秒・CFG 3・生成32ステップを固定。captionなし。試聴用であり自動音質評価ではありません。</p>",
    ]
    for name in names:
        blocks.append(f"<h2>{html.escape(name)}</h2><table><tr><th>更新数</th><th>音声</th></tr>")
        for row in records:
            if row["character_group"] == name:
                blocks.append(
                    f"<tr><td>{row['updates']}</td><td><audio controls preload='none' src='{Path(row['path']).name}'></audio></td></tr>"
                )
        blocks.append("</table>")
    blocks.append("</html>")
    (directory / "index.html").write_text("\n".join(blocks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("curves", "evaluate", "audio", "all"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/speaker_inversion/006_16char_2000_20261106")
    )
    args = parser.parse_args()
    output = args.output.resolve()
    os.environ["IRODORI_SDPA_CUDNN"] = "0"
    os.environ["IRODORI_ATTENTION_BACKEND"] = "sdpa"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TMPDIR"] = str(output / "tmp")
    os.environ["MPLCONFIGDIR"] = str(output / "tmp" / "matplotlib")
    tempfile.tempdir = str(output / "tmp")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    identity = json.loads((output / "run.json").read_text())
    cfg = identity["config"]
    dataset = SpeakerDataset(
        "data/speaker_inversion/dataset_v1", [r["character_group"] for r in identity["characters"]]
    )
    if args.stage in ("evaluate", "all"):
        evaluate_milestones(output, dataset, cfg)
    if args.stage in ("curves", "evaluate", "all"):
        plots(output, curves(output))
    if args.stage in ("audio", "all"):
        listening_samples(output, dataset, cfg)


if __name__ == "__main__":
    main()
