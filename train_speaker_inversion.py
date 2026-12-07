"""Train/evaluate/export a bank of direct per-character speaker embeddings.

Only frozen real-audio/text caches are read from SSD. Checkpoints and exports are
written to the HDD output directory. No reference encoder or Resampler is used.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from irodori_tts.palette_io import atomic_json, file_sha256, fingerprint, read_jsonl, write_jsonl
from irodori_tts.palette_runtime import load_base
from irodori_tts.speaker_bank_training import (
    CharacterSampler,
    SpeakerBank,
    SpeakerDataset,
    atomic_torch_save,
    evaluate_character,
    speaker_losses,
)
from irodori_tts.speaker_inversion import (
    SPEAKER_EMBEDDING_KEY,
    save_speaker_inversion_safetensors,
)
from irodori_tts.speaker_logging import (
    configure_wandb_metrics,
    validation_metrics,
    wandb_summary,
)


def validate_config(cfg):
    for key in (
        "tokens",
        "speaker_dim",
        "characters_per_batch",
        "utterances_per_character",
        "updates_per_character",
        "eval_every_updates",
        "eval_batch_size",
        "save_every_steps",
        "log_every_steps",
    ):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("learning_rate", "gradient_clip", "duration_huber_delta"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in ("init_std", "weight_decay", "duration_weight", "tensor_cache_mib"):
        if not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"{key} must be finite and non-negative")
    if cfg["precision"] not in ("bf16", "fp32"):
        raise ValueError("precision must be bf16 or fp32")
    if not cfg["eval_timesteps"] or any(not 0 < t < 1 for t in cfg["eval_timesteps"]):
        raise ValueError("Evaluation timesteps must be strictly between 0 and 1")
    if any(
        not isinstance(n, int) or not 0 <= n <= cfg["updates_per_character"]
        for n in cfg.get("snapshot_updates", [])
    ):
        raise ValueError("snapshot_updates must be valid per-character update counts")


def load_teacher(dataset, cfg, device):
    asset = dataset.pointer["identity"]["assets"]["base"]
    if file_sha256(Path(asset["path"])) != asset["sha256"]:
        raise ValueError("Base checkpoint does not match the cached conditioning")
    base, _ = load_base(asset["path"], device=device, precision=cfg["precision"])
    if base.cfg.speaker_dim != cfg["speaker_dim"]:
        raise ValueError("Speaker dimension does not match the base model")
    for name in ("pretrained_text_backbone", "text_encoder", "caption_encoder", "speaker_encoder"):
        setattr(base, name, None)
    base.set_gradient_checkpointing(cfg["gradient_checkpointing"])
    assert not any(p.requires_grad for p in base.parameters())
    return base


def mean_metrics(values):
    return {key: sum(v[key] for v in values) / len(values) for key in values[0]}


def save_banks(output, bank, best, sampler, best_updates, identity):
    metadata = {"identity": fingerprint(identity), "character_mapping": "characters.jsonl"}
    for name, embeddings in (("last", bank.snapshot()), ("best", best)):
        path = output / f"{name}.bank.safetensors"
        temporary = path.with_suffix(path.suffix + ".tmp")
        save_file(
            {
                "embeddings": embeddings.contiguous(),
                "initial_embedding": bank.initial.detach().cpu().contiguous(),
                "updates": torch.tensor(sampler.updates),
                "selected_updates": torch.tensor(
                    sampler.updates if name == "last" else best_updates
                ),
            },
            str(temporary),
            metadata=metadata,
        )
        temporary.replace(path)


def load_bank(output, dataset, weights):
    path = output / f"{'last' if weights == 'initial' else weights}.bank.safetensors"
    identity = json.loads((output / "run.json").read_text())
    with safe_open(str(path), framework="pt") as handle:
        if handle.metadata()["identity"] != fingerprint(identity):
            raise ValueError("Bank identity mismatch")
    if read_jsonl(output / "characters.jsonl") != dataset.characters:
        raise ValueError("Bank character mapping mismatch")
    payload = load_file(str(path))
    cfg = identity["config"]
    if payload["embeddings"].shape != (len(dataset.characters), cfg["tokens"], cfg["speaker_dim"]):
        raise ValueError("Bank embedding shape mismatch")
    if not all(torch.isfinite(value).all() for value in payload.values()):
        raise ValueError("Non-finite speaker bank")
    return payload


def export_bank(output, dataset, weights="best"):
    payload = load_bank(output, dataset, weights)
    directory = output / "exports" / weights
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for character, embedding, updates, selected_update in zip(
        dataset.characters,
        payload["embeddings"],
        payload["updates"],
        payload["selected_updates"],
        strict=True,
    ):
        if int(updates) == 0:
            continue
        name = fingerprint(character["character_group"])[:16] + ".speaker.safetensors"
        path = directory / name
        temporary = path.with_name("tmp_" + path.name)
        save_speaker_inversion_safetensors(temporary, {SPEAKER_EMBEDDING_KEY: embedding})
        temporary.replace(path)
        records.append(
            {
                **character,
                "path": str(path),
                "sha256": file_sha256(path),
                "updates": int(updates),
                "selected_update": int(selected_update),
            }
        )
    write_jsonl(directory / "manifest.jsonl", records)
    # SAE inputs retain the independent CHARACTER split; no audio split is reused
    # as a proxy for it. A row is one entire 8 x D embedding, never 8 examples.
    for split in ("train", "validation", "test"):
        write_jsonl(
            directory / f"sae_{split}.jsonl", [r for r in records if r["sae_split"] == split]
        )
    return directory / "manifest.jsonl"


def train(cfg, output, dataset, identity, args):
    checkpoint = output / "trainer_last.pt"
    if checkpoint.exists() and not args.resume:
        raise ValueError("Output already has a checkpoint; use --resume or a new --output")
    if args.resume and not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    base = load_teacher(dataset, cfg, args.device)
    torch.manual_seed(cfg["seed"])
    if base.device.type == "cuda":
        torch.cuda.manual_seed_all(cfg["seed"])
        torch.cuda.reset_peak_memory_stats()
    bank = SpeakerBank(
        len(dataset.names), cfg["tokens"], cfg["speaker_dim"], cfg["init_std"], cfg["seed"]
    ).to(base.device)
    optimizer = torch.optim.AdamW(
        bank.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    sampler = CharacterSampler(dataset.splits["train"], cfg["seed"])
    generator = torch.Generator(device=base.device).manual_seed(cfg["seed"] + 1)
    best = bank.snapshot()
    best_metrics = [None] * len(dataset.names)
    initial_metrics = [None] * len(dataset.names)
    best_updates = [0] * len(dataset.names)
    step, elapsed = 0, 0.0
    initial_metrics_logged = False
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Checkpoint config/dataset/character mapping changed")
        bank.load_state_dict(state["bank"])
        optimizer.load_state_dict(state["optimizer"])
        sampler.load_state_dict(state["sampler"])
        generator.set_state(state["generator"])
        torch.set_rng_state(state["torch_rng"])
        if base.device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        best, best_metrics, best_updates = (
            state["best"],
            state["best_metrics"],
            state["best_updates"],
        )
        initial_metrics, step, elapsed = (
            state["initial_metrics"],
            state["step"],
            state["elapsed_seconds"],
        )
        initial_metrics_logged = state.get("initial_metrics_logged", False)
    run = None
    if args.wandb_mode != "disabled":
        import wandb

        previous = output / "wandb.json"
        run_id = (
            json.loads(previous.read_text())["id"] if args.resume and previous.exists() else None
        )
        run = wandb.init(
            project=cfg["wandb_project"],
            name=cfg["name"],
            dir=str(output),
            config={**cfg, "characters": len(dataset.names)},
            mode=args.wandb_mode,
            id=run_id,
            resume="allow" if run_id else None,
        )
        atomic_json(previous, {"id": run.id, "url": run.url})
        configure_wandb_metrics(run)
    start = time.monotonic()
    saved_snapshots = set()

    def save(complete=False):
        atomic_torch_save(
            checkpoint,
            {
                "schema": "speaker_bank_trainer_v1",
                "identity": identity,
                "bank": bank.state_dict(),
                "optimizer": optimizer.state_dict(),
                "sampler": sampler.state_dict(),
                "generator": generator.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if base.device.type == "cuda" else [],
                "best": best,
                "best_metrics": best_metrics,
                "best_updates": best_updates,
                "initial_metrics": initial_metrics,
                "initial_metrics_logged": initial_metrics_logged,
                "step": step,
                "elapsed_seconds": elapsed + time.monotonic() - start,
                "complete": complete,
            },
        )
        save_banks(output, bank, best, sampler, best_updates, identity)

    def snapshot_due():
        update = min(sampler.updates)
        return (
            update == max(sampler.updates)
            and update in cfg.get("snapshot_updates", [])
            and update not in saved_snapshots
        )

    def snapshot():
        update = min(sampler.updates)
        directory = output / "snapshots" / f"updates_{update:05d}"
        directory.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for name in (
            "run.json",
            "characters.jsonl",
            "trainer_last.pt",
            "best.bank.safetensors",
            "last.bank.safetensors",
        ):
            destination = directory / name
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            shutil.copyfile(output / name, temporary)
            temporary.replace(destination)
            hashes[name] = file_sha256(destination)
        atomic_json(
            directory / "snapshot.json", {"step": step, "updates": update, "sha256": hashes}
        )
        saved_snapshots.add(update)

    def validate(characters, log):
        results = []
        for i in characters:
            metrics = evaluate_character(base, dataset, i, bank.embeddings[i], cfg)
            results.append(metrics)
            if initial_metrics[i] is None:
                initial_metrics[i] = metrics
            if best_metrics[i] is None or metrics["loss"] < best_metrics[i]["loss"]:
                best[i] = bank.embeddings[i].detach().cpu()
                best_metrics[i], best_updates[i] = metrics, sampler.updates[i]
            log.write(
                json.dumps(
                    {
                        "step": step,
                        "character_group": dataset.names[i],
                        "updates": sampler.updates[i],
                        **metrics,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        log.flush()
        return results

    # The checkpoint is the authority on resume. Discard trailing observations
    # from work after that checkpoint, so logs do not silently duplicate steps.
    for filename in ("metrics.jsonl", "validation.jsonl"):
        path = output / filename
        if path.exists():
            if args.resume:
                records = [r for r in read_jsonl(path) if r["step"] <= step]
                if filename == "validation.jsonl":
                    records = [
                        r
                        for r in records
                        if initial_metrics[dataset.name_to_index[r["character_group"]]] is not None
                    ]
                write_jsonl(path, records)
            else:
                path.write_text("")
    with (
        (output / "metrics.jsonl").open("a") as train_log,
        (output / "validation.jsonl").open("a") as valid_log,
    ):
        try:
            missing = [i for i, value in enumerate(initial_metrics) if value is None]
            for offset in range(0, len(missing), 32):
                validate(missing[offset : offset + 32], valid_log)
                print(
                    json.dumps(
                        {
                            "stage": "initial_validation",
                            "characters": min(offset + 32, len(missing)),
                            "total": len(missing),
                        }
                    ),
                    flush=True,
                )
                save()
            if run is not None and not initial_metrics_logged:
                run.log(
                    {
                        "step": 0,
                        **validation_metrics(
                            "initial_validation_macro", mean_metrics(initial_metrics)
                        ),
                        **validation_metrics(
                            "best_validation_macro", mean_metrics(initial_metrics)
                        ),
                    }
                )
                initial_metrics_logged = True
            if snapshot_due():
                save()
                snapshot()
            while min(sampler.updates) < cfg["updates_per_character"]:
                if args.stop_after_steps is not None and step >= args.stop_after_steps:
                    break
                chosen, indices, speakers = sampler.next(
                    cfg["characters_per_batch"],
                    cfg["utterances_per_character"],
                    cfg["updates_per_character"],
                )
                batch = dataset.batch(indices, base)
                optimizer.zero_grad(set_to_none=True)
                values = speaker_losses(
                    base, batch, bank(speakers, dtype=base.dtype), cfg, generator=generator
                )
                # Sum character means: each parameter sees the same gradient scale
                # as its own independent optimizer, even for a partial last batch.
                loss = (
                    values["loss"]
                    .reshape(len(chosen), cfg["utterances_per_character"])
                    .mean(1)
                    .sum()
                )
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss")
                loss.backward()
                norms = [
                    torch.nn.utils.clip_grad_norm_(
                        [bank.embeddings[i]], cfg["gradient_clip"], error_if_nonfinite=True
                    )
                    for i in chosen
                ]
                if any(p.grad is not None for p in base.parameters()):
                    raise RuntimeError("Frozen base received gradients")
                optimizer.step()
                for i in chosen:
                    sampler.updates[i] += 1
                step += 1
                evaluated = [
                    i
                    for i in chosen
                    if sampler.updates[i] % cfg["eval_every_updates"] == 0
                    or sampler.updates[i] == cfg["updates_per_character"]
                ]
                validation_values = validate(evaluated, valid_log) if evaluated else []
                if step % cfg["log_every_steps"] == 0 or step == 1 or evaluated:
                    record = {
                        "step": step,
                        "updates_min": min(sampler.updates),
                        "updates_max": max(sampler.updates),
                        "elapsed_seconds": elapsed + time.monotonic() - start,
                        "gradient_norm": float(torch.stack(norms).mean()),
                        **{"train/" + k: float(v.detach().mean()) for k, v in values.items()},
                    }
                    if validation_values:
                        record.update(
                            {
                                "validation/" + k: v
                                for k, v in mean_metrics(validation_values).items()
                            }
                        )
                        record["validation/characters_evaluated"] = len(evaluated)
                        # All characters have now completed the same evaluation
                        # interval; report their selected-checkpoint macro mean.
                        if min(sampler.updates) == max(sampler.updates):
                            record.update(
                                validation_metrics(
                                    "best_validation_macro", mean_metrics(best_metrics)
                                )
                            )
                    train_log.write(json.dumps(record) + "\n")
                    train_log.flush()
                    print(json.dumps(record), flush=True)
                    if run is not None:
                        run.log(record)
                if step % cfg["save_every_steps"] == 0 or snapshot_due():
                    save()
                    if snapshot_due():
                        snapshot()
            complete = min(sampler.updates) >= cfg["updates_per_character"]
            save(complete)
            exported = export_bank(output, dataset) if complete else None
            summary = {
                "complete": complete,
                "step": step,
                "characters": len(dataset.names),
                "updates_min": min(sampler.updates),
                "updates_max": max(sampler.updates),
                "trainable_parameters": sum(p.numel() for p in bank.parameters()),
                "base_frozen_and_no_base_gradients": True,
                "initial_validation_macro": mean_metrics(initial_metrics),
                "best_validation_macro": mean_metrics(best_metrics),
                "elapsed_seconds": elapsed + time.monotonic() - start,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3
                if base.device.type == "cuda"
                else None,
                "exports": str(exported) if exported else None,
                "test_evaluated": False,
            }
            atomic_json(output / "training_summary.json", summary)
            if run is not None:
                run.log(
                    {
                        "step": step,
                        **validation_metrics("best_validation_macro", mean_metrics(best_metrics)),
                    }
                )
                run.summary.update(wandb_summary(summary))
            print(json.dumps(summary), flush=True)
        finally:
            if run is not None:
                run.finish()


def evaluate(cfg, output, dataset, args):
    base = load_teacher(dataset, cfg, args.device)
    payload = load_bank(output, dataset, args.weights)
    records = []
    for i, character in enumerate(dataset.characters):
        embedding = (
            payload["initial_embedding"] if args.weights == "initial" else payload["embeddings"][i]
        )
        if args.weights != "initial" and int(payload["updates"][i]) == 0:
            raise ValueError("Evaluate trained characters only; this bank is incomplete")
        metrics = evaluate_character(base, dataset, i, embedding, cfg, split=args.split)
        records.append({**character, **metrics})
        if (i + 1) % 32 == 0:
            print(
                json.dumps({"stage": "evaluate", "characters": i + 1, "total": len(dataset.names)}),
                flush=True,
            )
    path = output / f"evaluation_{args.weights}_{args.split}.json"
    metric_keys = ("loss", "fm_mse", "duration_huber", "duration_frames_mae")
    atomic_json(
        path,
        {
            "weights": args.weights,
            "split": args.split,
            "macro": mean_metrics([{k: r[k] for k in metric_keys} for r in records]),
            "characters": records,
            "scope": "Fixed-noise real-audio loss, not a perceptual score.",
        },
    )
    print(f"Evaluation saved: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("train", "evaluate", "export"), nargs="?", default="train"
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/speaker_inversion_bank_v1.json")
    )
    parser.add_argument("--dataset", type=Path, default=Path("data/speaker_inversion/dataset_v1"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/speaker_inversion/005_bank_v1")
    )
    parser.add_argument(
        "--character", action="append", help="Exact character_group; repeat to select a subset"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--stop-after-steps", type=int, help="Gracefully save after this total step count"
    )
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--weights", choices=("best", "last", "initial"), default="best")
    args = parser.parse_args()
    if args.stop_after_steps is not None and args.stop_after_steps < 0:
        parser.error("--stop-after-steps must be non-negative")
    if args.stage == "export" and args.weights == "initial":
        parser.error("--weights initial is only supported for evaluation")
    cfg = json.loads(args.config.read_text())
    validate_config(cfg)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    os.environ["IRODORI_SDPA_CUDNN"] = "0"
    if cfg["deterministic"]:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        os.environ["IRODORI_ATTENTION_BACKEND"] = "sdpa"
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "tmp"
    temporary.mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(temporary)
    tempfile.tempdir = str(temporary)
    dataset = SpeakerDataset(args.dataset, args.character, cfg["tensor_cache_mib"])
    identity = {
        "schema": "speaker_bank_v1",
        "config": cfg,
        "dataset_manifest_sha256": dataset.pointer["training_manifest_sha256"],
        "cache_identity": dataset.pointer["identity"],
        "characters": dataset.characters,
        "device_type": torch.device(args.device).type,
    }
    run_path = output / "run.json"
    if run_path.exists():
        if json.loads(run_path.read_text()) != identity:
            raise ValueError("Output belongs to a different config/dataset/character selection")
    elif args.stage != "train" or args.resume:
        raise FileNotFoundError(run_path)
    else:
        atomic_json(run_path, identity)
        write_jsonl(output / "characters.jsonl", dataset.characters)
    if args.stage == "train":
        train(cfg, output, dataset, identity, args)
    elif args.stage == "evaluate":
        evaluate(cfg, output, dataset, args)
    else:
        print(export_bank(output, dataset, args.weights))


if __name__ == "__main__":
    main()
