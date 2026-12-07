"""One-character inversion pilot using real audio targets and frozen cached conditions.

Original audio, provenance, checkpoints and reports live in --output (HDD).
Only immutable training tensors live in --cache-root (SSD). No SAE is trained.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import html
import json
import math
import os
import random
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from irodori_tts.codec import DACVAECodec, patchify_latent, unpatchify_latent
from irodori_tts.duration import build_duration_features
from irodori_tts.palette_io import atomic_json, file_sha256, fingerprint, read_jsonl, write_jsonl
from irodori_tts.palette_runtime import encode_reference, load_base
from irodori_tts.palette_training import masked_mse, padded
from irodori_tts.rf import draw_initial_noise, sample_euler_rf_cfg
from irodori_tts.speaker_inversion import (
    SPEAKER_EMBEDDING_KEY,
    SpeakerInversionEmbedding,
    save_speaker_inversion_safetensors,
)
from irodori_tts.speaker_logging import (
    configure_wandb_metrics,
    validation_metrics,
    wandb_summary,
)
from irodori_tts.text_normalization import normalize_text


def prepare_data(cfg, output):
    import pyarrow.parquet as pq
    import requests

    from prepare_palette_dataset import decode_audio

    manifest = output / "dataset.jsonl"
    if manifest.exists():
        rows = read_jsonl(manifest)
        for row in rows:
            assert file_sha256(output / row["audio_path"]) == row["audio_sha256"]
        return rows
    candidates = [
        r
        for r in pq.read_table(cfg["metadata"]).to_pylist()
        if r["char_id"] == cfg["character_id"]
        and r["voice_text"]
        and cfg["min_seconds"] <= r["time"] <= cfg["max_seconds"]
    ]
    (output / "audio").mkdir(exist_ok=True)

    def fetch(row):
        path = output / "audio" / (row["id"] + ".flac")
        if not path.exists():
            for attempt in range(3):
                try:
                    response = requests.get(row["file_url"], timeout=(15, 60))
                    response.raise_for_status()
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
            wave, sr = decode_audio(response.content, Path(row["filename"]).suffix)
            if not np.isfinite(wave).all() or np.abs(wave).max() >= 0.999999:
                raise ValueError(f"Invalid or clipped source: {row['id']}")
            sf.write(path, wave, sr, subtype="PCM_24")
        wave, sr = sf.read(path, dtype="float32", always_2d=True)
        if not cfg["min_seconds"] <= len(wave) / sr <= cfg["max_seconds"]:
            raise ValueError(f"Duration mismatch: {row['id']}")
        return {
            "id": row["id"],
            "text": normalize_text(row["voice_text"]),
            "caption": f"場面：{row['voice_title']}。",
            "source_metadata": row,
            "audio_path": str(path.relative_to(output)),
            "audio_sha256": file_sha256(path),
            "pcm_sha256": hashlib.sha256(wave.tobytes()).hexdigest(),
            "seconds": len(wave) / sr,
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        downloaded = list(pool.map(fetch, candidates))
    rows, texts, pcms = [], set(), set()
    for row in sorted(downloaded, key=lambda r: r["id"]):
        if row["text"] in texts or row["pcm_sha256"] in pcms:
            continue
        texts.add(row["text"])
        pcms.add(row["pcm_sha256"])
        rows.append(row)
    random.Random(cfg["seed"]).shuffle(rows)
    nv, nt = cfg["validation_clips"], cfg["test_clips"]
    assert len(rows) >= nv + nt + cfg["batch_size"]
    for i, row in enumerate(rows):
        row["split"] = "test" if i < nt else "validation" if i < nt + nv else "train"
    write_jsonl(manifest, rows)
    summary = {
        "character": cfg["character_name"],
        "clips": len(rows),
        "seconds": sum(r["seconds"] for r in rows),
        "splits": {s: sum(r["split"] == s for r in rows) for s in ("train", "validation", "test")},
        "source_revision": cfg["source_revision"],
        "metadata_sha256": file_sha256(Path(cfg["metadata"])),
        "caption_policy": "Source scene titles only; no inferred emotion labels.",
        "quality_scope": "Decode, finite, peak, duration and exact text/PCM duplicate checks; no ASR audit.",
    }
    atomic_json(output / "dataset_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return rows


@torch.no_grad()
def text_conditions(base, tokenizer, text, caption):
    ids, mask = tokenizer.batch_encode([text])
    cap_ids, cap_mask = tokenizer.batch_encode([caption])
    assert max(ids.shape[1], cap_ids.shape[1]) <= 256
    ids, mask, cap_ids, cap_mask = [v.to(base.device) for v in (ids, mask, cap_ids, cap_mask)]
    values = base.encode_conditions(
        ids,
        mask,
        None,
        None,
        caption_input_ids=cap_ids,
        caption_mask=cap_mask,
        speaker_state_override=torch.zeros(1, 8, base.cfg.speaker_dim, device=base.device),
    )
    features = build_duration_features(
        [text], token_counts=mask.sum(dim=1), max_text_len=256, has_speaker=[True]
    ).to(base.device)
    return {
        "text_ids": ids[0],
        "text": values[0][0],
        "text_mask": mask[0],
        "caption_ids": cap_ids[0],
        "caption": values[4][0],
        "caption_mask": cap_mask[0],
        "duration_features": features[0],
    }


def prepare_cache(cfg, output, root, assets, rows):
    identity = {"config": cfg, "dataset": fingerprint(rows), "assets": assets}
    directory = root / "speaker_inversion" / fingerprint(identity)[:16]
    directory.mkdir(parents=True, exist_ok=True)
    pointer = {"directory": str(directory), "identity": identity, "complete": False}
    base, tokenizer = load_base(assets["base"]["path"])
    codec = DACVAECodec.load(assets["codec"]["path"], dtype=torch.float32)
    rate = codec.sample_rate / codec.model.hop_length
    with torch.no_grad():
        for i, row in enumerate(rows):
            path = directory / (row["id"] + ".safetensors")
            if not path.exists():
                latent = codec.encode_file(output / row["audio_path"])
                tensors = text_conditions(base, tokenizer, row["text"], row["caption"])
                tensors["x0"] = patchify_latent(latent, base.cfg.latent_patch_size)[0]
                tensors["reference"] = encode_reference(base, latent)[0]
                tensors["log_frames"] = torch.log1p(
                    torch.tensor(float(latent.shape[1]), device=base.device)
                )
                assert all(torch.isfinite(t).all() for t in tensors.values())
                save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(path))
            if (i + 1) % 10 == 0:
                print(f"Cached {i + 1}/{len(rows)} real audio/text pairs", flush=True)
    pointer.update(
        complete=True,
        frames_per_second=rate,
        tensors={r["id"]: file_sha256(directory / (r["id"] + ".safetensors")) for r in rows},
    )
    atomic_json(output / "cache.json", pointer)
    del base, codec
    gc.collect()
    torch.cuda.empty_cache()


def load_cache(output, rows):
    pointer = json.loads((output / "cache.json").read_text())
    assert pointer["complete"] and pointer["identity"]["dataset"] == fingerprint(rows)
    data = {}
    for r in rows:
        path = Path(pointer["directory"]) / (r["id"] + ".safetensors")
        assert file_sha256(path) == pointer["tensors"][r["id"]]
        data[r["id"]] = load_file(str(path))
    return data, pointer


def batch_for(rows, data, device):
    values = [data[r["id"]] for r in rows]
    batch = {}
    for name in ("x0", "text", "caption"):
        state, mask = padded([v[name] for v in values])
        batch[name] = state.to(device)
        batch[name + "_mask"] = mask.to(device)
    for name in ("duration_features", "log_frames"):
        batch[name] = torch.stack([v[name] for v in values]).to(device)
    return batch


def duration_prediction(base, batch, speaker):
    count = speaker.shape[0]
    return base.predict_duration_log_frames(
        text_state=batch["text"],
        text_mask=batch["text_mask"],
        speaker_state=speaker,
        speaker_mask=torch.ones(speaker.shape[:2], device=base.device, dtype=torch.bool),
        caption_state=batch["caption"],
        caption_mask=batch["caption_mask"],
        duration_features=batch["duration_features"],
        has_speaker=torch.ones(count, device=base.device, dtype=torch.bool),
        has_caption=torch.ones(count, device=base.device, dtype=torch.bool),
        detach_condition=False,
    )


def losses(base, batch, speaker, cfg, generator, fixed_t=None):
    x0 = batch["x0"].float()
    noise = torch.randn(x0.shape, device=base.device, generator=generator)
    t = (
        torch.randn(x0.shape[0], device=base.device, generator=generator)
        .sigmoid()
        .clamp(0.001, 0.999)
    )
    if fixed_t is not None:
        t.fill_(fixed_t)
    xt = ((1 - t[:, None, None]) * x0 + t[:, None, None] * noise).to(base.dtype)
    xt = xt.masked_fill(~batch["x0_mask"][..., None], 0)
    prediction = base.forward_with_encoded_conditions(
        xt,
        t,
        batch["text"],
        batch["text_mask"],
        speaker,
        torch.ones(speaker.shape[:2], device=base.device, dtype=torch.bool),
        batch["caption"],
        batch["caption_mask"],
        latent_mask=batch["x0_mask"],
    )
    fm = masked_mse(prediction, noise - x0, batch["x0_mask"])
    log_frames = duration_prediction(base, batch, speaker).float()
    duration = F.huber_loss(log_frames, batch["log_frames"], delta=cfg["duration_huber_delta"])
    total = fm + cfg["duration_weight"] * duration
    return total, {
        "loss": total,
        "fm_mse": fm,
        "duration_huber": duration,
        "duration_frames_mae": (log_frames.expm1() - batch["log_frames"].expm1()).abs().mean(),
    }


@torch.no_grad()
def evaluate_loss(base, embedding, rows, data, cfg):
    totals = []
    generator = torch.Generator(device=base.device).manual_seed(cfg["seed"] + 91)
    for row in rows:
        batch = batch_for([row], data, base.device)
        speaker = embedding[None].to(device=base.device, dtype=base.dtype)
        for t in (0.15, 0.35, 0.65, 0.85):
            _, metrics = losses(base, batch, speaker, cfg, generator, fixed_t=t)
            totals.append({k: float(v) for k, v in metrics.items()})
    return {k: float(np.mean([m[k] for m in totals])) for k in totals[0]}


def train(cfg, output, assets, rows):
    import wandb

    data, pointer = load_cache(output, rows)
    base, _ = load_base(assets["base"]["path"])
    for name in ("pretrained_text_backbone", "text_encoder", "caption_encoder", "speaker_encoder"):
        setattr(base, name, None)
    base.set_gradient_checkpointing(False)
    torch.manual_seed(cfg["seed"])
    embedding = SpeakerInversionEmbedding(
        num_tokens=cfg["tokens"], speaker_dim=base.cfg.speaker_dim, init_std=cfg["init_std"]
    ).to(base.device)
    optimizer = torch.optim.AdamW(embedding.parameters(), lr=cfg["learning_rate"], weight_decay=0)
    assert not any(p.requires_grad for p in base.parameters())
    assert sum(p.numel() for p in embedding.parameters()) == 6144
    training = [r for r in rows if r["split"] == "train"]
    validation = [r for r in rows if r["split"] == "validation"]
    run = wandb.init(project=cfg["wandb_project"], name=cfg["name"], dir=str(output), config=cfg)
    configure_wandb_metrics(run)
    atomic_json(output / "wandb.json", {"id": run.id, "url": run.url, "path": run.path})
    generator = torch.Generator(device=base.device).manual_seed(cfg["seed"] + 1)
    rng, order = random.Random(cfg["seed"]), []
    best, best_step = math.inf, None
    start = time.monotonic()
    records = []

    def save(name):
        save_speaker_inversion_safetensors(
            output / (name + ".speaker.safetensors"),
            {SPEAKER_EMBEDDING_KEY: embedding.embedding.detach().cpu()},
        )

    save("initial")
    with (output / "metrics.jsonl").open("w") as log:
        for step in range(cfg["steps"] + 1):
            metrics = {"step": step}
            if step:
                while len(order) < cfg["batch_size"]:
                    shuffled = training.copy()
                    rng.shuffle(shuffled)
                    order.extend(shuffled)
                selected, order = order[: cfg["batch_size"]], order[cfg["batch_size"] :]
                batch = batch_for(selected, data, base.device)
                speaker, _ = embedding(
                    batch_size=len(selected), device=base.device, dtype=base.dtype
                )
                optimizer.zero_grad(set_to_none=True)
                loss, values = losses(base, batch, speaker, cfg, generator)
                assert torch.isfinite(loss)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(embedding.parameters(), cfg["gradient_clip"])
                assert torch.isfinite(grad) and grad > 0
                assert all(p.grad is None for p in base.parameters())
                optimizer.step()
                metrics.update({"train/" + k: float(v.detach()) for k, v in values.items()})
                metrics["train/gradient_norm"] = float(grad)
            if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
                valid = evaluate_loss(base, embedding.embedding, validation, data, cfg)
                metrics.update({"validation/" + k: v for k, v in valid.items()})
                if step == 0:
                    metrics.update(validation_metrics("initial_validation", valid))
                if step == cfg["steps"]:
                    metrics.update(validation_metrics("final_validation", valid))
                if valid["loss"] < best:
                    best, best_step = valid["loss"], step
                    save("best")
                save(f"step_{step:04d}")
                metrics["embedding_rms"] = float(
                    embedding.embedding.detach().square().mean().sqrt()
                )
                metrics["best_validation_loss"] = best
                print(json.dumps(metrics), flush=True)
            metrics["elapsed_seconds"] = time.monotonic() - start
            records.append(metrics)
            log.write(json.dumps(metrics) + "\n")
            log.flush()
            run.log(metrics)
        save("last")
        torch.save(
            {
                "embedding": embedding.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": cfg["steps"],
                "generator": generator.get_state(),
                "order_ids": [r["id"] for r in order],
                "random_state": rng.getstate(),
                "config": cfg,
            },
            output / "trainer_last.pt",
        )
    summary = {
        "steps": cfg["steps"],
        "best_step": best_step,
        "best_validation_loss": best,
        "initial_validation": {k: v for k, v in records[0].items() if k.startswith("validation/")},
        "final_validation": {k: v for k, v in records[-1].items() if k.startswith("validation/")},
        "trainable_parameters": 6144,
        "base_frozen_and_no_base_gradients": True,
        "training_seconds": time.monotonic() - start,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "cache": pointer["directory"],
        "wandb": run.url,
    }
    atomic_json(output / "training_summary.json", summary)
    run.summary.update(wandb_summary(summary))
    run.finish()
    del base, optimizer
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def evaluate(cfg, output, assets, rows):
    data, pointer = load_cache(output, rows)
    base, tokenizer = load_base(assets["base"]["path"])
    embeddings = {
        name: load_file(str(output / (name + ".speaker.safetensors")))[SPEAKER_EMBEDDING_KEY]
        for name in ("initial", "best", "last")
    }
    training = [r for r in rows if r["split"] == "train"]
    reference = min(training, key=lambda r: abs(r["seconds"] - 8))
    embeddings["reference"] = data[reference["id"]]["reference"]
    test = [r for r in rows if r["split"] == "test"]
    report = {
        "test_metrics": {},
        "reference_id": reference["id"],
        "samples": [],
        "cfg_scale": cfg["cfg_scale"],
        "steps": cfg["generation_steps"],
        "reference_scope": "One training clip; inversion uses all training clips.",
        "metrics_scope": "Fixed noise and four timesteps per held-out utterance; not a perceptual score.",
    }
    for name, value in embeddings.items():
        report["test_metrics"][name] = evaluate_loss(base, value, test, data, cfg)
    print(json.dumps(report["test_metrics"]), flush=True)
    codec = DACVAECodec.load(assets["codec"]["path"], dtype=torch.float32)
    rate = pointer["frames_per_second"]
    samples = [
        {
            "text": r["text"],
            "caption": r["caption"],
            "original": r["audio_path"],
            "fixed_frames": len(data[r["id"]]["x0"]),
            "kind": "test",
        }
        for r in test[:2]
    ]
    samples.extend(
        {"text": normalize_text(text), "caption": "場面：会話。", "kind": "novel"}
        for text in cfg["novel_texts"]
    )
    assert all(s["text"] not in {r["text"] for r in training} for s in samples)
    (output / "generated").mkdir(exist_ok=True)
    for index, sample in enumerate(samples):
        conditions = text_conditions(base, tokenizer, sample["text"], sample["caption"])
        batch = {key: value[None] for key, value in conditions.items()}
        batch["text_mask"] = batch["text_mask"].bool()
        predicted, states = {}, {}
        for name, value in embeddings.items():
            speaker = value[None].to(device=base.device, dtype=base.dtype)
            states[name] = speaker
            frames = float(duration_prediction(base, batch, speaker).expm1())
            assert math.isfinite(frames)
            predicted[name] = frames
        fixed = sample.get("fixed_frames", round(predicted["reference"]))
        sample["predicted_seconds"] = {k: v / rate for k, v in predicted.items()}
        sample["outputs"] = []
        for mode in ("fixed", "native"):
            arrays, group = [], []
            for name, speaker in states.items():
                frames = fixed if mode == "fixed" else round(predicted[name])
                frames = max(round(1 * rate), min(round(20 * rate), frames))
                length = math.ceil(frames / base.cfg.latent_patch_size)
                noise, _, _ = draw_initial_noise(
                    cfg["seed"] + index,
                    (1, length, base.cfg.patched_latent_dim),
                    device=base.device,
                    dtype=base.dtype,
                )
                latent = sample_euler_rf_cfg(
                    base,
                    batch["text_ids"],
                    batch["text_mask"],
                    None,
                    None,
                    length,
                    caption_input_ids=batch["caption_ids"],
                    caption_mask=batch["caption_mask"],
                    speaker_state_override=speaker,
                    speaker_mask_override=torch.ones(
                        speaker.shape[:2], device=base.device, dtype=torch.bool
                    ),
                    num_steps=cfg["generation_steps"],
                    cfg_scale=cfg["cfg_scale"],
                    cfg_guidance_mode="joint",
                    seed=cfg["seed"] + index,
                    initial_noise=noise,
                )
                wave = (
                    codec.decode_latent(
                        unpatchify_latent(
                            latent, base.cfg.latent_patch_size, base.cfg.latent_dim
                        ).float()
                    )[0, 0]
                    .cpu()
                    .numpy()
                )
                assert np.isfinite(wave).all() and wave.size
                filename = f"generated/{index}_{mode}_{name}.wav"
                sf.write(output / filename, wave, codec.sample_rate, subtype="FLOAT")
                record = {
                    "route": name,
                    "mode": mode,
                    "path": filename,
                    "seconds": len(wave) / codec.sample_rate,
                    "peak": float(np.abs(wave).max()),
                    "rms": float(np.sqrt(np.mean(wave**2))),
                    "noise_sha256": hashlib.sha256(
                        noise.view(torch.uint8).cpu().numpy().tobytes()
                    ).hexdigest(),
                }
                arrays.append(wave)
                group.append(record)
            if mode == "fixed":
                assert len({r["noise_sha256"] for r in group}) == 1
            gain = min(1.0, 0.98 / max(np.abs(a).max() for a in arrays))
            for record, wave in zip(group, arrays, strict=True):
                record["playback_path"] = record["path"].replace(".wav", "_play.wav")
                record["playback_gain"] = float(gain)
                sf.write(
                    output / record["playback_path"],
                    wave * gain,
                    codec.sample_rate,
                    subtype="PCM_24",
                )
            sample["outputs"].extend(group)
        report["samples"].append(sample)
        atomic_json(output / "evaluation.json", report)
        print(f"Generated comparison {index + 1}/{len(samples)}", flush=True)
    build_report(cfg, output, report, reference)


def build_report(cfg, output, report, reference):
    labels = {
        "initial": "学習前",
        "best": "SI：validation最良",
        "last": "SI：500更新",
        "reference": "従来の音声参照",
    }

    def audio(path):
        return f'<audio controls preload="none" src="{html.escape(path, quote=True)}"></audio>'

    parts = [
        "<!doctype html><html lang='ja'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>8トークン Speaker Inversion</title><style>body{font:16px/1.7 system-ui;max-width:1100px;margin:30px auto;padding:0 20px;color:#192433}article{border-top:1px solid #ddd;padding:20px 0}.players{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}audio{width:100%}table{border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}@media(max-width:600px){.players{grid-template-columns:1fr}}</style>",
        f"<h1>{html.escape(cfg['character_name'])}：8トークン Speaker Inversion</h1>",
        "<p>凍結モデル・実音声ターゲット・AdamW 1e-2・500更新。学習前、validation最良、最終重み、1件の音声参照を比較。</p>",
        "<p>感情ラベルは推定せず、元データの場面名をcaptionに使用。参照方式は学習splitの1発話、SIは学習split全発話を使用。</p>",
        "<p>固定長版はtest文では実音声長、新規文では従来参照の予測長を使用し、初期ノイズも統一。通常版は各方式の予測長を使用。32 Euler steps・joint CFG 3。</p>",
        "<p>再生ファイルは4方式共通のゲインで必要な場合のみピークを抑制。rawのfloat WAVも保存。試聴前に音量を調整できます。</p>",
        "<h2>従来方式に使った参照音声</h2>",
        audio(reference["audio_path"]),
        f"<p>{html.escape(reference['text'])}</p>",
        "<h2>未使用test発話の損失</h2><p>固定ノイズ・4時刻でのFM損失。知覚的な声の類似度を表す数値ではありません。</p><table><tr><th>条件</th><th>FM MSE</th><th>発話長MAE（秒）</th></tr>",
    ]
    pointer = json.loads((output / "cache.json").read_text())
    for route, metrics in report["test_metrics"].items():
        parts.append(
            f"<tr><td>{labels[route]}</td><td>{metrics['fm_mse']:.5f}</td><td>{metrics['duration_frames_mae'] / pointer['frames_per_second']:.3f}</td></tr>"
        )
    parts.append("</table>")
    summary = json.loads((output / "training_summary.json").read_text())
    parts.append(
        f"<p>今回のvalidation最良は{summary['best_step']}更新です。"
        "testは今回の埋め込み学習とcheckpoint選択に使用していません。"
        "音声参照とSIでは使用する学習音声の数が異なります。"
        "音色の再現性は試聴で確認してください。</p>"
    )
    if (output / "learning_curve.png").exists():
        parts.append(
            "<h2>学習曲線</h2><img src='learning_curve.png' style='width:100%;height:auto' "
            "alt='FM損失は低下する一方、validationの発話長誤差は増加。埋め込みRMSは増加。'>"
        )
    for sample in report["samples"]:
        parts.extend(
            [
                f"<article><h2>{'未使用test文' if sample['kind'] == 'test' else '新規文'}</h2><p>{html.escape(sample['text'])}</p>",
                f"<p>{html.escape(sample['caption'])}</p>",
            ]
        )
        if "original" in sample:
            parts.extend(["<p>元の実音声</p>", audio(sample["original"])])
        for mode in ("fixed", "native"):
            parts.append(
                f"<h3>{'長さ・初期ノイズ統一' if mode == 'fixed' else '各方式の予測長'}</h3><div class='players'>"
            )
            for item in sample["outputs"]:
                if item["mode"] == mode:
                    parts.append(
                        f"<div><strong>{labels[item['route']]}</strong><p>{item['seconds']:.2f}秒</p>{audio(item['playback_path'])}</div>"
                    )
            parts.append("</div>")
        parts.append("</article>")
    parts.append(
        "<p><a href='training_summary.json'>学習結果</a> · <a href='evaluation.json'>生成設定と評価</a> · <a href='dataset.jsonl'>データ出典</a></p><script>const ps=[...document.querySelectorAll('audio')];ps.forEach(p=>p.addEventListener('play',()=>ps.forEach(q=>{if(q!==p)q.pause()})));</script></html>"
    )
    (output / "index.html").write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["data", "cache", "train", "evaluate"])
    parser.add_argument(
        "--config", type=Path, default=Path("configs/speaker_inversion_pilot_004.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cache-root", type=Path, default=Path("/home/plat/.cache/irodori-palette")
    )
    args = parser.parse_args()
    output, root = args.output.resolve(), args.cache_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "tmp").mkdir(exist_ok=True)
    os.environ.update(
        HF_HUB_CACHE=str(root / "hub"),
        HF_XET_CACHE=str(root / "xet"),
        TORCH_HOME=str(root / "torch"),
        TMPDIR=str(output / "tmp"),
        IRODORI_SDPA_CUDNN="0",
    )
    tempfile.tempdir = str(output / "tmp")
    cfg = json.loads(args.config.read_text())
    if (output / "config.json").exists():
        assert json.loads((output / "config.json").read_text()) == cfg
    atomic_json(output / "config.json", cfg)
    assets = json.loads((root / "models.json").read_text())
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    if args.stage == "data":
        prepare_data(cfg, output)
        return
    assert torch.cuda.is_available(), "GPU stages need host CUDA access"
    rows = read_jsonl(output / "dataset.jsonl")
    if args.stage == "cache":
        prepare_cache(cfg, output, root, assets, rows)
    elif args.stage == "train":
        if (output / "training_summary.json").exists():
            raise FileExistsError("Training already complete; use a new output for another run")
        train(cfg, output, assets, rows)
    else:
        evaluate(cfg, output, assets, rows)


if __name__ == "__main__":
    main()
