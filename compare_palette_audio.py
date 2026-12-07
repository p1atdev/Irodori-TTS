"""Generate held-out audio comparisons: original reference, Resampler, and SAE.

Native duration preserves each branch's duration prediction. Fixed duration uses
the original branch's length and identical initial noise across all branches.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import html
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file

from irodori_tts.palette_io import (
    atomic_json,
    configure_cache,
    file_sha256,
    fingerprint,
    read_jsonl,
    safe_relative,
)
from irodori_tts.palette_runtime import (
    duration_log_frames,
    encode_text,
    load_adapter,
    load_base,
)
from irodori_tts.rf import draw_initial_noise, sample_euler_rf_cfg

ROUTES = {"reference": "元の参照条件", "resampler": "Resampler", "sae": "SAE再構成"}


def build_page(output, report):
    def audio(path):
        return f'<audio controls preload="none" src="{html.escape(path, quote=True)}"></audio>'

    sections = []
    for character in report["characters"]:
        parts = [
            f"<section><h2>{html.escape(character['label'])}</h2>",
            "<p>参照に使った元音声</p>",
            audio(character["reference_audio"]),
            f'<p class="transcript">{html.escape(character["transcript"])}</p>',
        ]
        for ti, text in enumerate(report["settings"]["texts"]):
            parts.append(f"<h3>文 {ti + 1}</h3><p>{html.escape(text)}</p>")
            for mode in ("native", "fixed"):
                group = next(
                    g
                    for g in character["comparisons"]
                    if g["text_index"] == ti and g["mode"] == mode
                )
                hidden = " hidden" if mode == "fixed" else ""
                parts.append(
                    f'<div class="comparison" data-mode="{mode}"{hidden}><div class="players">'
                )
                for route in ROUTES:
                    record = group["variants"][route]
                    parts.append(
                        f'<div><strong>{ROUTES[route]}</strong><p class="duration">{record["seconds"]:.2f} 秒</p>{audio(record["audio"])}</div>'
                    )
                parts.append(
                    '</div><p class="sequence">3方式を順に聴く（元の参照条件 → Resampler → SAE、間隔0.8秒）</p>'
                )
                parts.append(audio(group["sequence_audio"]))
                parts.append("</div>")
        parts.append("</section>")
        sections.append("".join(parts))
    page = (
        """<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>未学習キャラの音声比較</title>
<style>body{font:16px/1.7 system-ui,sans-serif;max-width:1120px;margin:36px auto;padding:0 24px;color:#172033}h1{font-size:28px}h2{font-size:22px}h3{font-size:18px;margin-top:28px}section{border-top:1px solid #dbe1ea;padding:20px 0 32px}.players{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}audio{width:100%;max-width:420px}.duration,.transcript,.note{color:#536174;font-size:14px}.duration{margin:4px 0}.sequence{margin-bottom:6px;font-size:14px}label{display:inline-block;margin:8px 16px 8px 0}input{accent-color:#2563eb}fieldset{border:1px solid #dbe1ea;border-radius:8px;padding:12px 16px}button{padding:8px 14px;cursor:pointer;font:inherit}a{color:#1d4ed8}[hidden]{display:none!important}@media(max-width:740px){.players{grid-template-columns:1fr}}:focus-visible{outline:3px solid #2563eb;outline-offset:3px}</style>
<h1>未学習キャラの音声比較</h1>
<p>今回のResampler・SAE学習に含まれないtestキャラ4人 × 新規テキスト2文。参照音声を共通にして3方式を比較します。</p>
<fieldset><legend>比較する生成長</legend><label><input type="radio" name="mode" value="native" checked>通常の生成（各条件の予測長）</label><label><input type="radio" name="mode" value="fixed">長さ・初期ノイズを統一</label></fieldset>
<p class="note">通常版は同じseedで各条件の予測長を使います。長さが異なる場合は初期ノイズの形状も変わります。統一版は元の参照条件の予測長と同じ初期ノイズを3方式で使います。32 Euler steps・joint CFG 3。ノイズ除去、無音トリミング、時間伸縮はしていません。再生用ファイルは必要な場合だけ3方式共通のゲインでピークを下げ、raw/には未調整float WAVを保存しています。</p>
<button id="stop" type="button">再生をすべて停止</button>
"""
        + "".join(sections)
        + """
<p><a href="manifest.json">生成設定・出典・検証記録</a></p>
<script>const players=[...document.querySelectorAll('audio')];function stop(){players.forEach(p=>p.pause())}document.querySelector('#stop').addEventListener('click',stop);players.forEach(p=>p.addEventListener('play',()=>players.forEach(q=>{if(q!==p)q.pause()})));document.querySelectorAll('input[name=mode]').forEach(r=>r.addEventListener('change',()=>{stop();document.querySelectorAll('[data-mode]').forEach(x=>x.hidden=x.dataset.mode!==r.value)}));</script></html>"""
    )
    (output / "index.html").write_text(page, encoding="utf-8")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/palette_listening.json"))
    parser.add_argument("--cache-root")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = configure_cache(args.cache_root)
    settings = json.loads(args.config.read_text())
    assert settings["steps"] > 0 and settings["max_seconds"] >= 2
    known_texts = json.loads(Path("configs/palette_texts.json").read_text())
    assert not set(settings["texts"]) & {s for values in known_texts.values() for s in values}
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assets = json.loads((root / "models.json").read_text())
    ref_pointer = json.loads((root / "references.json").read_text())
    assert ref_pointer["settings"]["base"] == assets["base"]["sha256"]
    assert ref_pointer["settings"]["codec"] == assets["codec"]["sha256"]
    references = read_jsonl(safe_relative(root, ref_pointer["index"]))
    ref_by_id = {r["sample_id"]: r for r in references}
    pseudo_pointer = json.loads((root / "pseudo.json").read_text())
    pseudo = read_jsonl(safe_relative(root, pseudo_pointer["index"]))
    resampler, rp = load_adapter(args.run / "resampler/last.pt", "resampler", args.device)
    assert rp["base_sha256"] == assets["base"]["sha256"]
    assert rp["data_identity"]["reference_key"] == ref_pointer["key"]
    assert rp["data_identity"]["cache_key"] == pseudo_pointer["key"]
    train_ids = set(rp["data_identity"]["train_ids"])
    validation_ids = set(rp["data_identity"]["validation_ids"])
    assert train_ids | validation_ids <= {r["sample_id"] for r in pseudo}
    used_groups = {
        r["character_group"] for r in pseudo if r["sample_id"] in train_ids | validation_ids
    }
    del rp
    sae, sp = load_adapter(args.run / "sae/last.pt", "sae", args.device)
    resampler_hash = file_sha256(args.run / "resampler/last.pt")
    assert sp["data_identity"]["resampler_sha256"] == resampler_hash
    used_groups |= {
        ref_by_id[i]["character_group"]
        for i in sp["data_identity"]["train_ids"] + sp["data_identity"]["validation_ids"]
    }
    del sp
    gc.collect()
    selected = []
    for entry in settings["characters"]:
        row = ref_by_id[entry["sample_id"]]
        assert row["split"] == "test" and row["character_group"] not in used_groups
        selected.append({**row, "label": entry["label"]})
    identity = {
        "settings": settings,
        "base": assets["base"]["sha256"],
        "codec": assets["codec"]["sha256"],
        "references": ref_pointer["key"],
        "resampler": resampler_hash,
        "sae": file_sha256(args.run / "sae/last.pt"),
    }
    report = {
        "settings": settings,
        "identity": identity,
        "key": fingerprint(identity),
        "held_out_from_both_training_and_validation": True,
        "comparison_order": list(ROUTES),
        "characters": [],
        "complete": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    if manifest.exists():
        raise FileExistsError("Use a new output directory to preserve the previous comparison")
    atomic_json(manifest, report)
    base, tokenizer = load_base(assets["base"]["path"], args.device, "bf16")
    from irodori_tts.codec import DACVAECodec, unpatchify_latent

    codec = DACVAECodec.load(assets["codec"]["path"], device=args.device, dtype=torch.float32)
    dataset_pointer = json.loads((root / "dataset.json").read_text())
    dataset_folder = safe_relative(root, dataset_pointer["manifest"]).parent
    rate = codec.sample_rate / codec.model.hop_length
    for row in selected:
        directory = args.output / row["source"]
        directory.mkdir(exist_ok=True)
        raw_dir = directory / "raw"
        raw_dir.mkdir(exist_ok=True)
        original_audio = safe_relative(dataset_folder, row["audio_path"])
        assert file_sha256(original_audio) == row["sha256"]
        wave, sr = sf.read(original_audio, dtype="float32", always_2d=True)
        reference_path = directory / "reference.wav"
        sf.write(reference_path, wave, sr, subtype="PCM_24")
        speaker = load_file(str(safe_relative(root, row["reference_path"])), device=args.device)[
            "speaker_state"
        ][None]
        speaker_mask = torch.ones(speaker.shape[:2], device=args.device, dtype=torch.bool)
        compressed = resampler(speaker.float(), speaker_mask)
        reconstructed, _ = sae(compressed)
        cmask = torch.ones(compressed.shape[:2], device=args.device, dtype=torch.bool)
        conditions = {
            "reference": (speaker.to(base.dtype), speaker_mask),
            "resampler": (compressed.to(base.dtype), cmask),
            "sae": (reconstructed.to(base.dtype), cmask),
        }
        character = {
            "sample_id": row["sample_id"],
            "character_group": row["character_group"],
            "label": row["label"],
            "source": row["source"],
            "source_key": row["source_key"],
            "source_repo": row["source_repo"],
            "source_revision": row["revision"],
            "reference_sha256": row["sha256"],
            "split": row["split"],
            "reference_audio": str(reference_path.relative_to(args.output)),
            "transcript": row["transcript"],
            "comparisons": [],
        }
        for ti, text in enumerate(settings["texts"]):
            ids, text_mask, text_state, duration_features = encode_text(base, tokenizer, text)
            predicted_frames = {}
            durations = {}
            for route, (state, mask) in conditions.items():
                prediction = torch.expm1(
                    duration_log_frames(base, text_state, text_mask, state, mask, duration_features)
                ).item()
                assert math.isfinite(prediction)
                durations[route] = prediction / rate
                predicted_frames[route] = max(
                    math.ceil(2 * rate),
                    min(math.floor(settings["max_seconds"] * rate), round(prediction)),
                )
            seed = settings["seed"] + ti
            generated = {}
            for mode in ("native", "fixed"):
                arrays, records = {}, {}
                for route, (state, mask) in conditions.items():
                    frames = predicted_frames[route if mode == "native" else "reference"]
                    length = math.ceil(frames / base.cfg.latent_patch_size)
                    cache_key = (route, length)
                    noise, _, _ = draw_initial_noise(
                        seed,
                        (1, length, base.cfg.patched_latent_dim),
                        device=base.device,
                        dtype=base.dtype,
                    )
                    noise_hash = hashlib.sha256(
                        noise.view(torch.uint8).cpu().numpy().tobytes()
                    ).hexdigest()
                    if cache_key not in generated:
                        empty = torch.zeros(1, 1, device=args.device, dtype=torch.long)
                        latent = sample_euler_rf_cfg(
                            base,
                            ids,
                            text_mask,
                            None,
                            None,
                            length,
                            caption_input_ids=empty,
                            caption_mask=empty.bool(),
                            speaker_state_override=state,
                            speaker_mask_override=mask,
                            num_steps=settings["steps"],
                            cfg_scale=settings["cfg_scale"],
                            cfg_guidance_mode="joint",
                            seed=seed,
                            initial_noise=noise.clone(),
                        )
                        audio = codec.decode_latent(
                            unpatchify_latent(
                                latent, base.cfg.latent_patch_size, base.cfg.latent_dim
                            ).float()
                        )
                        generated[cache_key] = audio[0, 0].float().cpu().numpy()
                    values = generated[cache_key]
                    assert (
                        np.isfinite(values).all()
                        and np.sqrt(np.mean(values.astype(np.float64) ** 2)) > 1e-5
                    )
                    arrays[route] = values
                    raw_path = raw_dir / f"{ti + 1:02d}_{mode}_{route}.wav"
                    sf.write(raw_path, values, codec.sample_rate, subtype="FLOAT")
                    records[route] = {
                        "raw_audio": str(raw_path.relative_to(args.output)),
                        "seconds": len(values) / codec.sample_rate,
                        "predicted_seconds": durations[route],
                        "latent_length": length,
                        "noise_sha256": noise_hash,
                        "raw_peak": float(np.abs(values).max()),
                        "raw_rms": float(np.sqrt(np.mean(values.astype(np.float64) ** 2))),
                    }
                # One common gain preserves loudness differences between branches.
                gain = min(1.0, 0.98 / max(r["raw_peak"] for r in records.values()))
                for route, values in arrays.items():
                    path = directory / f"{ti + 1:02d}_{mode}_{route}.wav"
                    sf.write(path, values * gain, codec.sample_rate, subtype="PCM_24")
                    records[route]["audio"] = str(path.relative_to(args.output))
                    records[route]["playback_gain"] = gain
                silence = np.zeros(round(0.8 * codec.sample_rate), dtype=np.float32)
                sequence = np.concatenate(
                    [
                        arrays["reference"] * gain,
                        silence,
                        arrays["resampler"] * gain,
                        silence,
                        arrays["sae"] * gain,
                    ]
                )
                path = directory / f"{ti + 1:02d}_{mode}_compare.wav"
                sf.write(path, sequence, codec.sample_rate, subtype="PCM_24")
                if mode == "fixed":
                    assert len({r["noise_sha256"] for r in records.values()}) == 1
                    assert len({r["seconds"] for r in records.values()}) == 1
                character["comparisons"].append(
                    {
                        "text_index": ti,
                        "mode": mode,
                        "seed": seed,
                        "sequence_audio": str(path.relative_to(args.output)),
                        "variants": records,
                    }
                )
            print(
                json.dumps(
                    {"character": row["label"], "text": ti + 1, "predicted_seconds": durations},
                    ensure_ascii=False,
                ),
                flush=True,
            )
        report["characters"].append(character)
        atomic_json(manifest, report)
    report["complete"] = True
    atomic_json(manifest, report)
    build_page(args.output, report)
    print(args.output.resolve() / "index.html", flush=True)


if __name__ == "__main__":
    main()
