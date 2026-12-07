"""Generate comparable, ordinary-text samples from selected native speaker exports."""

from __future__ import annotations

import argparse
import html
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest
from irodori_tts.palette_io import atomic_json, file_sha256, fingerprint, read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/speaker_inversion/dataset_v1"))
    args = parser.parse_args()
    run = args.run.resolve()
    output = run / "samples_by_dataset"
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "tmp"
    temporary.mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(temporary)
    tempfile.tempdir = str(temporary)
    os.environ["IRODORI_SDPA_CUDNN"] = "0"
    os.environ["IRODORI_ATTENTION_BACKEND"] = "sdpa"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)

    selection = json.loads(args.selection.read_text())
    identity = json.loads((run / "run.json").read_text())
    assets = identity["cache_identity"]["assets"]
    exports = {r["character_group"]: r for r in read_jsonl(run / "exports/best/manifest.jsonl")}
    rows = read_jsonl(args.dataset / "training_manifest.jsonl")
    if file_sha256(args.dataset / "training_manifest.jsonl") != identity["dataset_manifest_sha256"]:
        raise ValueError("Dataset does not match this training run")
    if selection["text"] in {r["text"] for r in rows}:
        raise ValueError("The listening text must be unseen in the dataset")
    for asset in assets.values():
        if file_sha256(Path(asset["path"])) != asset["sha256"]:
            raise ValueError("Model asset hash mismatch")
    for character in selection["characters"]:
        entry = exports[character["character_group"]]
        if file_sha256(Path(entry["path"])) != entry["sha256"]:
            raise ValueError("Speaker embedding hash mismatch")
    request = {
        "selection": selection,
        "assets": assets,
        "embeddings": [exports[r["character_group"]] for r in selection["characters"]],
        "num_steps": 32,
        "cfg_scale": 3.0,
        "cfg_guidance_mode": "joint",
        "cfg_min_t": 0.0,
        "cfg_max_t": 1.0,
        "caption": None,
        "seconds": None,
        "max_seconds": 20.0,
        "trim_tail": True,
        "model_precision": "bf16",
        "codec_precision": "fp32",
        "split_rare_tokens": False,
    }
    request_path = output / "request.json"
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        raise ValueError("Existing sample request differs; choose a new output directory")
    atomic_json(request_path, request)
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
    records = []
    with torch.inference_mode():
        for character in selection["characters"]:
            entry = exports[character["character_group"]]
            result = runtime.synthesize(
                SamplingRequest(
                    text=selection["text"],
                    ref_embed=entry["path"],
                    caption=None,
                    seconds=None,
                    max_seconds=20.0,
                    num_steps=32,
                    cfg_guidance_mode="joint",
                    cfg_scale_text=3.0,
                    cfg_scale_caption=3.0,
                    cfg_scale_speaker=3.0,
                    cfg_min_t=0.0,
                    cfg_max_t=1.0,
                    seed=selection["seed"],
                    trim_tail=True,
                )
            )
            waveform = result.audio.detach().float().cpu().numpy().reshape(-1)
            if not waveform.size or not np.isfinite(waveform).all():
                raise ValueError("Invalid generated waveform")
            rms = float(np.sqrt(np.mean(waveform**2)))
            if rms < 1e-6:
                raise ValueError("Silent generated waveform")
            path = output / character["filename"]
            sf.write(path, waveform, result.sample_rate, subtype="FLOAT")
            records.append(
                {
                    **character,
                    "source": entry["source"],
                    "path": str(path),
                    "selected_update": entry["selected_update"],
                    "embedding_sha256": entry["sha256"],
                    "text": selection["text"],
                    "seed": result.used_seed,
                    "seconds": len(waveform) / result.sample_rate,
                    "sample_rate": result.sample_rate,
                    "peak": float(np.abs(waveform).max()),
                    "rms": rms,
                    "sha256": file_sha256(path),
                    "inference_messages": result.messages,
                }
            )
            write_jsonl(output / "manifest.jsonl", records)
            print(
                json.dumps(
                    {
                        k: records[-1][k]
                        for k in ("label", "selected_update", "seconds", "peak", "rms")
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    blocks = [
        "<!doctype html><html lang='ja'><meta charset='utf-8'><title>学習済み8キャラの音声サンプル</title>",
        "<style>body{font:16px/1.65 system-ui;max-width:920px;margin:32px auto;padding:0 20px}article{padding:12px 0;border-bottom:1px solid #ddd}audio{width:min(100%,600px)}</style>",
        "<h1>学習済み8キャラの音声サンプル</h1>",
        f"<p>{html.escape(selection['text'])}</p>",
        "<p>各キャラのvalidation bestを使用。共通seed、captionなし、長さはモデル予測、生成32ステップ、CFG 3。全て今回生成した音声です。</p>",
    ]
    for row in records:
        blocks.append(
            f"<article><p>{html.escape(row['label'])}（best: {row['selected_update']:,}更新）</p><audio controls preload='none' src='{html.escape(Path(row['path']).name)}'></audio></article>"
        )
    blocks.append("<p>eroge_v2は元データの匿名IDで表示しています。</p></html>")
    (output / "index.html").write_text("\n".join(blocks))
    atomic_json(
        output / "verification.json",
        {
            "complete": True,
            "samples": len(records),
            "request_fingerprint": fingerprint(request),
            "finite_non_silent": True,
            "model_and_embedding_hashes_verified": True,
            "text_absent_from_dataset": True,
        },
    )


if __name__ == "__main__":
    main()
