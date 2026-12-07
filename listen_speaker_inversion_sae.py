"""Compare original, reconstructed, and single-feature edited speaker embeddings."""

from __future__ import annotations

import argparse
import html
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file

from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest
from irodori_tts.palette_io import atomic_json, file_sha256, read_jsonl
from irodori_tts.speaker_inversion import SPEAKER_EMBEDDING_KEY, save_speaker_inversion_safetensors
from train_speaker_inversion_sae import create_model, load_inputs

CONDITIONS = {
    "original": "元の埋め込み",
    "reconstructed": "SAE復元",
    "ablated": "特徴を0倍",
    "amplified": "特徴を2倍",
}


def choose_cases(codes, rows, diagnostics):
    # Maximize the lowest training activation rate across sources. Then find
    # held-out examples where an intervention actually changes the embedding.
    sizes = Counter(row["source"] for row in rows["train"])

    def rank(feature):
        lowest_rate = min(feature["source_counts"][s] / n for s, n in sizes.items())
        return lowest_rate, feature["distinct_characters"], -feature["feature"]

    for feature in sorted(diagnostics["train"], key=rank, reverse=True):
        index = feature["feature"]
        cases = []
        for source in sorted(sizes):
            active = [
                r
                for r in rows["validation"]
                if r["source"] == source and codes[r["index"], index] > 0
            ]
            if active:
                cases.append(max(active, key=lambda r: codes[r["index"], index].item()))
        if len(cases) >= 2:
            return index, cases
    raise ValueError("No feature shared by validation speakers from at least two sources")


def plot_history(run, output):
    os.environ["MPLCONFIGDIR"] = str(output / "tmp")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history = read_jsonl(run / "history.jsonl")
    best_step = json.loads((run / "results.json").read_text())["best_step"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    for ax, split in zip(axes, ("train", "validation"), strict=True):
        ax.plot(
            [r["step"] for r in history], [100 * r[f"{split}/variance_explained"] for r in history]
        )
        ax.axvline(best_step, color="#bd5c26", linestyle="--", label=f"Selected step {best_step}")
        ax.set(
            xlabel="Optimizer step",
            ylabel="Variance explained (%)",
            title=split.title(),
            ylim=(0, None),
        )
        ax.grid(alpha=0.2)
        ax.legend()
    fig.savefig(output / "reconstruction.png", dpi=150)
    plt.close(fig)


def write_report(output, experiment, results):
    e = html.escape
    parts = [
        "<!doctype html><html lang='ja'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>Speaker Inversion SAEの評価と試聴</title><style>body{font:16px/1.6 system-ui;max-width:960px;margin:30px auto;padding:0 16px}img{max-width:100%}.audio{display:grid;grid-template-columns:repeat(auto-fit,minmax(205px,1fr));gap:12px}audio{width:100%}table{border-collapse:collapse}th,td{padding:5px 15px;border-bottom:1px solid #ccc;text-align:right}section{border-bottom:1px solid #ddd;padding-bottom:16px}</style>",
        "<h1>Speaker Inversion SAE</h1>",
        f"<p>512特徴、キャラ単位のTop-K 8。RAdamScheduleFree、学習率 {results['learning_rate']}。validationで選んだ{results['best_step']}ステップの辞書を使用。</p>",
        "<p>下表はtrainの平均埋め込みを基準にした二乗誤差の減少率です。</p><table><tr><th>分割</th><th>キャラ数</th><th>SAE</th><th>PCA 8</th><th>PCA 512</th></tr>",
    ]
    for split, values in results["selected_metrics"].items():
        base = results["baseline_variance_explained"][split]
        parts.append(
            f"<tr><td>{e(split)}</td><td>{results['split_counts'][split]}</td><td>{100 * values['variance_explained']:.2f}%</td><td>{100 * base['train_pca_8']:.2f}%</td><td>{100 * base['train_pca_512']:.2f}%</td></tr>"
        )
    parts.extend(
        [
            "</table><img src='reconstruction.png' alt='trainとvalidationの再構成の推移'>",
            f"<h2>特徴 {experiment['feature']} の操作</h2>",
            f"<p>共通の文章「{e(experiment['text'])}」。seed {experiment['seed']}、32生成ステップ、CFG 3。各キャラの再生順は元の埋め込み、SAE復元、特徴を0倍、2倍。発話長は各条件でTTSが予測しています。</p>",
            "<p>特徴はtrainで各ソースの発火率を求め、その最小値が高い順に選びました。各ソースから、この特徴が最も強く発火したvalidationキャラを試聴用に選んでいます。</p>",
        ]
    )
    for case in experiment["cases"]:
        parts.append(
            f"<section><h3>{e(case['character_group'])}</h3><p>元の活性値 {case['activation']:.2f}</p><div class='audio'>"
        )
        for name, label in CONDITIONS.items():
            sample = case["samples"][name]
            parts.append(
                f"<label>{label}（{sample['seconds']:.2f}秒）<audio controls preload='none' src='{e(sample['file'])}'></audio></label>"
            )
        parts.append("</div></section>")
    parts.append("</html>")
    (output / "index.html").write_text("\n".join(parts))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    output = run / "listening"
    tmp = output / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp)
    tempfile.tempdir = str(tmp)
    os.environ.update(
        IRODORI_SDPA_CUDNN="0", IRODORI_ATTENTION_BACKEND="sdpa", CUBLAS_WORKSPACE_CONFIG=":4096:8"
    )
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    config = json.loads((run / "config.json").read_text())
    results = json.loads((run / "results.json").read_text())
    if file_sha256(run / "best.safetensors") != results["best_sha256"]:
        raise ValueError("Selected checkpoint hash changed")
    model = create_model(config).eval()
    model.load_state_dict(load_file(str(run / "best.safetensors")))
    bank, rows = load_inputs(config)
    codes = load_file(str(run / "codes.safetensors"))["codes"]
    diagnostics = json.loads((run / "feature_diagnostics.json").read_text())
    feature, cases = choose_cases(codes, rows, diagnostics)
    source_run = Path(config["input"]["run"])
    assets = json.loads((source_run / "run.json").read_text())["cache_identity"]["assets"]
    for asset in assets.values():
        if file_sha256(Path(asset["path"])) != asset["sha256"]:
            raise ValueError("TTS or codec hash changed")
    previous = json.loads((source_run / "listening_selection.json").read_text())
    experiment = {
        "feature": feature,
        "seed": previous["seed"],
        "text": previous["text"],
        "best_sha256": results["best_sha256"],
        "cases": [],
    }
    tts = InferenceRuntime.from_key(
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
    for row in cases:
        index = row["index"]
        original = bank[index : index + 1]
        z = codes[index : index + 1]
        torch.testing.assert_close(model.encode(original), z, rtol=1e-4, atol=1e-4)
        zero, double = z.clone(), z.clone()
        zero[:, feature] = 0
        double[:, feature] *= 2
        conditions = {
            "original": original,
            "reconstructed": model.decode(z),
            "ablated": model.decode(zero),
            "amplified": model.decode(double),
        }
        case = {
            "character_group": row["character_group"],
            "index": index,
            "source": row["source"],
            "activation": z[0, feature].item(),
            "samples": {},
        }
        pieces = []
        for name, embedding in conditions.items():
            stem = f"{index:04d}_{name}"
            embedding_path = output / (stem + ".speaker.safetensors")
            save_speaker_inversion_safetensors(
                embedding_path, {SPEAKER_EMBEDDING_KEY: embedding[0]}
            )
            sample = tts.synthesize(
                SamplingRequest(
                    text=experiment["text"],
                    seed=experiment["seed"],
                    ref_embed=str(embedding_path),
                    num_steps=32,
                    max_seconds=20.0,
                    cfg_guidance_mode="joint",
                    cfg_scale_text=3.0,
                    cfg_scale_speaker=3.0,
                    cfg_scale_caption=3.0,
                    cfg_min_t=0.0,
                    cfg_max_t=1.0,
                    trim_tail=True,
                )
            )
            wave = sample.audio.detach().float().cpu().reshape(-1).numpy()
            if not wave.size or not np.isfinite(wave).all() or np.sqrt(np.mean(wave**2)) < 1e-6:
                raise ValueError(f"Invalid audio for {stem}")
            path = output / (stem + ".wav")
            sf.write(path, wave, sample.sample_rate, subtype="FLOAT")
            pieces.extend([wave, np.zeros(round(sample.sample_rate * 0.65), dtype=np.float32)])
            case["samples"][name] = {
                "file": path.name,
                "seconds": len(wave) / sample.sample_rate,
                "sha256": file_sha256(path),
            }
        combined = output / f"{index:04d}_comparison.wav"
        sf.write(combined, np.concatenate(pieces[:-1]), sample.sample_rate, subtype="FLOAT")
        case["comparison"] = combined.name
        experiment["cases"].append(case)
        print(json.dumps(case, ensure_ascii=False), flush=True)
    atomic_json(output / "manifest.json", experiment)
    plot_history(run, output)
    write_report(output, experiment, results)


if __name__ == "__main__":
    main()
