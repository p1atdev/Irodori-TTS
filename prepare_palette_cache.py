"""Build resumable SSD caches: references, pseudo target latents, SAE features."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from irodori_tts.palette_io import (
    atomic_json,
    configure_cache,
    file_sha256,
    fingerprint,
    read_jsonl,
    require_space,
    safe_relative,
    write_jsonl,
)


def save_tensors(path, tensors, key):
    import torch
    from safetensors.torch import save_file

    for name, value in tensors.items():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"Non-finite tensor {name} for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in tensors.items()},
        str(temporary),
        metadata={"cache_key": key},
    )
    temporary.replace(path)


def valid_cache(path, key):
    from safetensors import safe_open

    if not path.is_file():
        return False
    with safe_open(path, framework="pt") as handle:
        if (handle.metadata() or {}).get("cache_key") != key:
            raise ValueError(f"Stale cache: {path}")
    return True


def subset(rows, limit):
    if not limit:
        return rows
    # Smoke runs include each split instead of consuming a source-ordered prefix.
    groups = [[r for r in rows if r["split"] == split] for split in ("train", "validation", "test")]
    result = []
    for i in range(max(map(len, groups))):
        for group in groups:
            if i < len(group):
                result.append(group[i])
                if len(result) == limit:
                    return result
    return result


def reference_cache(args, root, assets):
    import soundfile as sf
    import torch

    from irodori_tts.codec import DACVAECodec
    from irodori_tts.palette_runtime import encode_reference, load_base

    pointer = json.loads((root / "dataset.json").read_text())
    manifest = safe_relative(root, pointer["manifest"])
    rows = read_jsonl(manifest)
    if fingerprint(rows) != pointer["fingerprint"]:
        raise ValueError("Dataset manifest changed after SSD staging")
    settings = {
        "dataset": pointer["fingerprint"],
        "base": assets["base"]["sha256"],
        "codec": assets["codec"]["sha256"],
        "normalize_db": -16.0,
        "precision": args.precision,
        "format": 1,
    }
    key = fingerprint(settings)
    folder = root / "references" / key[:16]
    folder.mkdir(parents=True, exist_ok=True)
    model, _ = load_base(assets["base"]["path"], args.device, args.precision)
    codec = DACVAECodec.load(assets["codec"]["path"], device=args.device, dtype=torch.float32)
    rows_to_process = subset(rows, args.limit)
    start = time.monotonic()
    for i, row in enumerate(rows_to_process):
        path = folder / f"{row['sample_id']}.safetensors"
        row_key = fingerprint([key, row["sha256"]])
        if not valid_cache(path, row_key):
            require_space(root, 8 * 1024**2)
            audio_path = safe_relative(manifest.parent, row["audio_path"])
            if file_sha256(audio_path) != row["sha256"]:
                raise ValueError(f"Input audio checksum mismatch: {audio_path}")
            wave, sr = sf.read(audio_path, dtype="float32", always_2d=True)
            with torch.no_grad():
                latent = codec.encode_waveform(torch.from_numpy(wave.T.copy()), sr)
                speaker = encode_reference(model, latent)
            save_tensors(
                path, {"ref_latent": latent[0].float(), "speaker_state": speaker[0]}, row_key
            )
        if (i + 1) % 25 == 0 or i + 1 == len(rows_to_process):
            print(
                json.dumps(
                    {
                        "stage": "references",
                        "done": i + 1,
                        "total": len(rows_to_process),
                        "elapsed_seconds": round(time.monotonic() - start, 1),
                    }
                ),
                flush=True,
            )
    available = [
        {**r, "reference_path": str((folder / f"{r['sample_id']}.safetensors").relative_to(root))}
        for r in rows
        if (folder / f"{r['sample_id']}.safetensors").exists()
    ]
    write_jsonl(folder / "index.jsonl", available)
    atomic_json(
        root / "references.json",
        {
            "index": str((folder / "index.jsonl").relative_to(root)),
            "key": key,
            "settings": settings,
            "complete": len(available) == len(rows),
            "sample_rate": codec.sample_rate,
            "hop_length": int(codec.model.hop_length),
            "clips": len(available),
            "expected_clips": len(rows),
        },
    )


def pseudo_cache(args, root, assets):
    import torch
    from safetensors.torch import load_file

    from irodori_tts.palette_runtime import duration_log_frames, encode_text, load_base
    from irodori_tts.rf import sample_euler_rf_cfg

    pointer = json.loads((root / "references.json").read_text())
    if pointer["settings"]["base"] != assets["base"]["sha256"]:
        raise ValueError("Reference features were encoded with a different base model")
    rows = read_jsonl(safe_relative(root, pointer["index"]))
    texts = json.loads(args.texts.read_text(encoding="utf-8"))
    if any(len(texts[s]) < args.targets_per_reference for s in ("train", "validation", "test")):
        raise ValueError("Too few distinct target texts for the requested targets per reference")
    text_sets = [set(texts[s]) for s in ("train", "validation", "test")]
    if any(text_sets[i] & text_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Target text pools must be disjoint between splits")
    settings = {
        "references": pointer["key"],
        "base": assets["base"]["sha256"],
        "texts": texts,
        "targets_per_reference": args.targets_per_reference,
        "steps": args.steps,
        "cfg_scale": args.cfg_scale,
        "max_seconds": args.max_seconds,
        "seed": args.seed,
        "precision": args.precision,
        "format": 1,
    }
    key = fingerprint(settings)
    folder = root / "pseudo" / key[:16]
    folder.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_base(assets["base"]["path"], args.device, args.precision)
    planned = []
    for row in rows:
        selected = random.Random(f"{args.seed}:{row['sample_id']}").sample(
            texts[row["split"]], args.targets_per_reference
        )
        for i, text in enumerate(selected):
            item_id = f"{row['sample_id']}_{i}"
            planned.append(
                {
                    "sample_id": item_id,
                    "reference_id": row["sample_id"],
                    "split": row["split"],
                    "character_group": row["character_group"],
                    "source": row["source"],
                    "reference_path": row["reference_path"],
                    "text": text,
                    "seed": int(fingerprint([args.seed, item_id])[:8], 16),
                    "pseudo_path": str((folder / f"{item_id}.safetensors").relative_to(root)),
                }
            )
    selected_rows = subset(planned, args.limit)
    start = time.monotonic()
    with torch.no_grad():
        for i, row in enumerate(selected_rows):
            path = safe_relative(root, row["pseudo_path"])
            row_key = fingerprint([key, row["sample_id"], row["text"], row["seed"]])
            if not valid_cache(path, row_key):
                require_space(root, 8 * 1024**2)
                ref = load_file(str(safe_relative(root, row["reference_path"])), device=args.device)
                speaker = ref["speaker_state"][None].to(model.dtype)
                mask = torch.ones(speaker.shape[:2], dtype=torch.bool, device=args.device)
                ids, text_mask, text_state, duration_features = encode_text(
                    model, tokenizer, row["text"]
                )
                log_frames = duration_log_frames(
                    model, text_state, text_mask, speaker, mask, duration_features
                )
                frames = int(round(torch.expm1(log_frames).item()))
                rate = pointer["sample_rate"] / pointer["hop_length"]
                frames = max(math.ceil(2 * rate), min(math.floor(args.max_seconds * rate), frames))
                length = math.ceil(frames / model.cfg.latent_patch_size)
                empty_caption = torch.zeros(1, 1, dtype=torch.long, device=args.device)
                x0 = sample_euler_rf_cfg(
                    model,
                    ids,
                    text_mask,
                    None,
                    None,
                    length,
                    caption_input_ids=empty_caption,
                    caption_mask=empty_caption.bool(),
                    speaker_state_override=speaker,
                    speaker_mask_override=mask,
                    num_steps=args.steps,
                    cfg_scale=args.cfg_scale,
                    cfg_guidance_mode="joint",
                    cfg_scale_caption=0.0,
                    seed=row["seed"],
                    t_schedule_mode="linear",
                )
                save_tensors(
                    path,
                    {
                        "x0": x0[0],
                        "text_state": text_state[0],
                        "duration_features": duration_features[0],
                        "teacher_log_frames": log_frames[0].reshape(1),
                    },
                    row_key,
                )
            if (i + 1) % 10 == 0 or i + 1 == len(selected_rows):
                print(
                    json.dumps(
                        {
                            "stage": "pseudo",
                            "done": i + 1,
                            "total": len(selected_rows),
                            "elapsed_seconds": round(time.monotonic() - start, 1),
                        }
                    ),
                    flush=True,
                )
    available = [r for r in planned if safe_relative(root, r["pseudo_path"]).exists()]
    write_jsonl(folder / "index.jsonl", available)
    atomic_json(
        root / "pseudo.json",
        {
            "index": str((folder / "index.jsonl").relative_to(root)),
            "key": key,
            "settings": settings,
            "complete": pointer["complete"] and len(available) == len(planned),
            "pairs": len(available),
            "expected_pairs": pointer["expected_clips"] * args.targets_per_reference,
        },
    )


def feature_cache(args, root):
    import torch
    from safetensors.torch import load_file

    from irodori_tts.palette_runtime import load_adapter

    if not args.resampler:
        raise ValueError("--resampler is required for features")
    pointer = json.loads((root / "references.json").read_text())
    rows = read_jsonl(safe_relative(root, pointer["index"]))
    model, payload = load_adapter(args.resampler, "resampler", args.device)
    if payload["data_identity"]["reference_key"] != pointer["key"]:
        raise ValueError("Resampler checkpoint and reference cache do not match")
    settings = {
        "reference_key": pointer["key"],
        "resampler_sha256": file_sha256(args.resampler),
        "resampler_config": model.config,
        "base_sha256": payload["base_sha256"],
        "format": 1,
    }
    key = fingerprint(settings)
    folder = root / "features" / key[:16]
    folder.mkdir(parents=True, exist_ok=True)
    available = []
    with torch.no_grad():
        for row in subset(rows, args.limit):
            path = folder / f"{row['sample_id']}.safetensors"
            if not valid_cache(path, key):
                state = load_file(
                    str(safe_relative(root, row["reference_path"])), device=args.device
                )["speaker_state"][None].float()
                mask = torch.ones(state.shape[:2], dtype=torch.bool, device=args.device)
                tokens = model(state, mask)
                save_tensors(path, {"tokens": tokens[0]}, key)
            available.append(
                {k: row[k] for k in ("sample_id", "split", "source", "character_group")}
            )
            available[-1]["feature_path"] = str(path.relative_to(root))
    write_jsonl(folder / "index.jsonl", available)
    atomic_json(
        args.feature_pointer or root / "features.json",
        {
            "index": str((folder / "index.jsonl").relative_to(root)),
            "key": key,
            "settings": settings,
            "complete": pointer["complete"] and len(available) == len(rows),
            "clips": len(available),
        },
    )
    print(
        json.dumps(
            {"stage": "features", "clips": len(available), "index": str(folder / "index.jsonl")}
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["models", "references", "pseudo", "features"])
    parser.add_argument("--cache-root")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument(
        "--limit", type=int, default=0, help="Smoke only: limit work; incomplete cache is marked"
    )
    parser.add_argument("--texts", type=Path, default=Path("configs/palette_texts.json"))
    parser.add_argument("--targets-per-reference", type=int, default=2)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--cfg-scale", type=float, default=3)
    parser.add_argument("--max-seconds", type=float, default=12)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--resampler", type=Path)
    parser.add_argument("--feature-pointer", type=Path, help="Write an isolated feature pointer")
    args = parser.parse_args()
    if args.limit < 0 or args.steps < 1 or args.targets_per_reference < 1 or args.max_seconds < 2:
        parser.error("Invalid limits or generation settings")
    root = configure_cache(args.cache_root)
    require_space(root)
    from irodori_tts.palette_runtime import ensure_models

    if args.stage == "features":
        feature_cache(args, root)
        return
    assets = ensure_models(root)
    if args.stage == "references":
        reference_cache(args, root, assets)
    elif args.stage == "pseudo":
        pseudo_cache(args, root, assets)
    else:
        print(json.dumps(assets, indent=2))


if __name__ == "__main__":
    main()
