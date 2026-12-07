"""Train Palette adapters with RAdamScheduleFree; base weights stay frozen."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from irodori_tts.palette_io import atomic_json, configure_cache, require_space


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache-root")
    parser.add_argument("--feature-pointer", type=Path, help="Immutable SAE feature-cache pointer")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--accumulation", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--eval-batches", type=int)
    parser.add_argument(
        "--allow-partial", action="store_true", help="Only for testing incomplete caches"
    )
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()
    root = configure_cache(args.cache_root)
    import torch
    import yaml
    from schedulefree import RAdamScheduleFree

    from irodori_tts.palette import TopKSAE, VoiceResampler
    from irodori_tts.palette_runtime import load_base, load_duration_model
    from irodori_tts.palette_training import (
        BatchOrder,
        FeatureActivity,
        PaletteDataset,
        resampler_loss,
        sae_loss,
        save_checkpoint,
    )

    config = yaml.safe_load(args.config.read_text())
    stage, cfg = config["stage"], config["train"]
    if stage not in ("resampler", "sae"):
        raise ValueError("stage must be resampler or sae")
    cfg.setdefault("save_every", cfg["max_steps"])
    cfg.setdefault("auxk_weight", 0.0)
    cfg.setdefault("fm_weight", 0.0)
    cfg.setdefault("save_best", False)
    cfg.setdefault("best_metric", "loss")
    if not math.isfinite(cfg["fm_weight"]) or cfg["fm_weight"] < 0:
        raise ValueError("fm_weight must be finite and nonnegative")
    if cfg["fm_weight"] and stage != "sae":
        raise ValueError("The added FM objective is supported for SAE only")
    if not math.isfinite(cfg["auxk_weight"]) or cfg["auxk_weight"] < 0:
        raise ValueError("auxk_weight must be finite and nonnegative")
    if cfg["auxk_weight"]:
        if stage != "sae" or any(
            not isinstance(cfg.get(key), int) or cfg[key] < 1
            for key in ("auxk_k", "auxk_dead_after_samples")
        ):
            raise ValueError("AuxK requires SAE stage and positive integer k/inactivity window")
    for name in ("max_steps", "batch_size", "eval_every", "eval_batches", "save_every"):
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)
    if args.accumulation is not None:
        cfg["gradient_accumulation_steps"] = args.accumulation
    if any(
        cfg[k] < 1
        for k in (
            "max_steps",
            "batch_size",
            "gradient_accumulation_steps",
            "eval_every",
            "save_every",
            "eval_batches",
            "log_every",
        )
    ):
        raise ValueError("Steps, batch sizes and intervals must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run on the GPU host")
    torch.manual_seed(cfg["seed"])
    torch.set_float32_matmul_precision("high")
    train = PaletteDataset(
        root,
        stage,
        "train",
        allow_partial=args.allow_partial,
        duration=bool(cfg["duration_weight"]),
        fm=bool(cfg["fm_weight"]),
        feature_pointer=args.feature_pointer,
    )
    valid = PaletteDataset(
        root,
        stage,
        "validation",
        allow_partial=args.allow_partial,
        duration=bool(cfg["duration_weight"]),
        fm=bool(cfg["fm_weight"]),
        feature_pointer=args.feature_pointer,
    )
    if {r["character_group"] for r in train.rows} & {r["character_group"] for r in valid.rows}:
        raise ValueError("Character leakage between train and validation")
    assets = json.loads((root / "models.json").read_text())
    reference_key = (
        train.pointer["settings"]["references"]
        if stage == "resampler"
        else train.pointer["settings"]["reference_key"]
    )
    data_identity = {
        "cache_key": train.pointer["key"],
        "reference_key": reference_key,
        "train_ids": [r["sample_id"] for r in train.rows],
        "validation_ids": [r["sample_id"] for r in valid.rows],
    }
    if stage == "sae":
        producer = train.pointer["settings"]["resampler_config"]
        if any(config["model"][key] != producer[key] for key in ("dim", "num_tokens")):
            raise ValueError("SAE dimensions do not match the feature-cache Resampler")
        data_identity["resampler_sha256"] = train.pointer["settings"]["resampler_sha256"]
        data_identity["duration_pseudo_key"] = train.duration_pseudo_key
        if cfg["fm_weight"]:
            data_identity["fm_pseudo_key"] = train.duration_pseudo_key
            data_identity["fm_target"] = "noise_minus_x0"
    expected_base = (
        train.pointer["settings"]["base"]
        if stage == "resampler"
        else train.pointer["settings"]["base_sha256"]
    )
    if assets["base"]["sha256"] != expected_base:
        raise ValueError("Base checkpoint differs from cache producer")
    model = (VoiceResampler if stage == "resampler" else TopKSAE)(**config["model"]).to(args.device)
    base = None
    if stage == "resampler" or cfg["fm_weight"]:
        base, _ = load_base(assets["base"]["path"], args.device, cfg["precision"])
        if model.config["dim"] != base.cfg.speaker_dim:
            raise ValueError("Resampler dimension does not match base model")
        # Cached conditioning makes these encoders unnecessary during distillation.
        for name in (
            "pretrained_text_backbone",
            "text_encoder",
            "caption_encoder",
            "speaker_encoder",
        ):
            setattr(base, name, None)
        base.set_gradient_checkpointing(cfg["gradient_checkpointing"])
    elif cfg["duration_weight"]:
        base = load_duration_model(assets["base"]["path"], args.device, cfg["precision"])
    optimizer = RAdamScheduleFree(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"], foreach=False
    )
    order = BatchOrder(len(train), cfg["seed"])
    step = 0
    feature_counts = (
        torch.zeros(config["model"]["features"], dtype=torch.long) if stage == "sae" else None
    )
    activity = (
        FeatureActivity(config["model"]["features"], cfg["auxk_dead_after_samples"])
        if cfg["auxk_weight"]
        else None
    )
    best_validation = None
    if args.resume:
        payload = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (
            payload["stage"] != stage
            or payload["model_config"] != config["model"]
            or payload["data_identity"] != data_identity
            or payload["base_sha256"] != expected_base
        ):
            raise ValueError("Checkpoint stage/model/data/base identity mismatch")
        if payload.get("weight_mode") != "eval":
            raise ValueError("Only eval-mode ScheduleFree checkpoints are supported")
        for name in (
            "seed",
            "batch_size",
            "gradient_accumulation_steps",
            "learning_rate",
            "weight_decay",
            "duration_weight",
            "summary_weight",
            "precision",
        ):
            if payload["train_config"][name] != cfg[name]:
                raise ValueError(f"Resume configuration changed: {name}")
        if payload["train_config"].get("auxk_weight", 0.0) != cfg["auxk_weight"]:
            raise ValueError("Resume configuration changed: auxk_weight")
        if payload["train_config"].get("fm_weight", 0.0) != cfg["fm_weight"]:
            raise ValueError("Resume configuration changed: fm_weight")
        if activity is not None:
            for name in ("auxk_k", "auxk_dead_after_samples"):
                if payload["train_config"].get(name) != cfg[name]:
                    raise ValueError(f"Resume configuration changed: {name}")
            if payload.get("feature_activity") is None:
                raise ValueError("AuxK checkpoint is missing feature activity state")
            activity.load_state_dict(payload["feature_activity"])
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        order.load_state_dict(payload["order"])
        step = payload["step"]
        feature_counts = payload["feature_counts"]
        saved_best = payload.get("best_validation")
        if saved_best and saved_best["metric"] == cfg["best_metric"]:
            best_validation = saved_best
        torch.set_rng_state(payload["rng_cpu"])
        if payload["rng_cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(payload["rng_cuda"])
        del payload
    elif stage == "sae":
        with torch.no_grad():
            total = torch.zeros_like(model.bias)
            for i in range(len(train)):
                total += train.batch([i], args.device)["tokens"].flatten(1)[0].float()
            model.bias.copy_(total / len(train))
    output = args.output.resolve()
    if (output / "last.pt").exists() and not args.resume:
        raise FileExistsError("Output already has last.pt; use --resume or a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "config.json", config)
    logger = None
    if args.wandb or cfg["wandb"]:
        import wandb

        logger = wandb.init(
            project=cfg.get("wandb_project", "irodori-palette"),
            name=cfg.get("wandb_name", output.name),
            dir=str(output),
            config=config,
        )
        # Training and validation emit separate records at the same optimizer
        # step. Use a custom x-axis so W&B does not drop the second record.
        logger.define_metric("step")
        logger.define_metric("*", step_metric="step")
        atomic_json(
            output / "wandb.json",
            {"id": logger.id, "path": logger.path, "url": logger.url, "name": logger.name},
        )
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    autocast_enabled = cfg["precision"] == "bf16" and args.device.startswith("cuda")

    def loss_for(data, generator=None):
        with torch.autocast(
            device_type="cuda" if args.device.startswith("cuda") else "cpu",
            dtype=torch.bfloat16,
            enabled=autocast_enabled,
        ):
            return (
                resampler_loss(model, base, data, cfg, generator=generator)
                if stage == "resampler"
                else sae_loss(model, base, data, cfg, activity=activity, generator=generator)
            )

    def evaluate():
        optimizer.eval()
        model.eval()
        metrics = defaultdict(float)
        seen = 0
        validation_counts = torch.zeros_like(feature_counts) if feature_counts is not None else None
        rng = torch.Generator(device=args.device).manual_seed(cfg["seed"] + 1)
        try:
            with torch.no_grad():
                for start in range(
                    0, min(len(valid), cfg["eval_batches"] * cfg["batch_size"]), cfg["batch_size"]
                ):
                    indices = validation_order[start : min(len(valid), start + cfg["batch_size"])]
                    _, values, counts = loss_for(valid.batch(indices, args.device), rng)
                    for key, value in values.items():
                        metrics[key] += float(value) * len(indices)
                    seen += len(indices)
                    if validation_counts is not None:
                        validation_counts += counts.cpu()
        finally:
            optimizer.train()
            model.train()
        result = {f"validation/{key}": value / seen for key, value in metrics.items()}
        if validation_counts is not None:
            result["validation/inactive_feature_fraction"] = float(
                (validation_counts == 0).float().mean()
            )
            result["validation/samples"] = seen
        return result

    def log(values):
        record = {"step": step, **values}
        if args.device.startswith("cuda"):
            record["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 1024**3
        print(json.dumps(record), flush=True)
        with (output / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        if logger:
            logger.log(record)

    optimizer.train()
    model.train()

    def checkpoint(path):
        required = sum(p.numel() * p.element_size() for p in model.parameters()) * 4
        require_space(output, required, reserve_gib=2)
        save_checkpoint(
            path,
            model,
            optimizer,
            stage=stage,
            step=step,
            order=order,
            data_identity=data_identity,
            base_sha256=expected_base,
            train_config=cfg,
            feature_counts=feature_counts,
            feature_activity=activity,
            best_validation=best_validation,
        )

    validation_order = torch.randperm(
        len(valid), generator=torch.Generator().manual_seed(cfg["seed"] + 2)
    ).tolist()
    log(evaluate())
    start_time = time.monotonic()
    while step < cfg["max_steps"]:
        optimizer.zero_grad(set_to_none=True)
        metrics = defaultdict(float)
        for _ in range(cfg["gradient_accumulation_steps"]):
            data = train.batch(order.next(cfg["batch_size"]), args.device)
            loss, values, counts = loss_for(data)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at step {step}")
            (loss / cfg["gradient_accumulation_steps"]).backward()
            for name, value in values.items():
                metrics[f"train/{name}"] += float(value) / cfg["gradient_accumulation_steps"]
            if counts is not None:
                feature_counts += counts.cpu()
                if activity is not None:
                    activity.update(counts, data["tokens"].shape[0])
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True
        )
        if float(norm) == 0:
            raise RuntimeError("Zero adapter gradient: check frozen student gradient path")
        optimizer.step()
        step += 1
        if step % cfg["log_every"] == 0 or step == cfg["max_steps"]:
            metrics["train/gradient_norm"] = float(norm)
            metrics["elapsed_seconds"] = time.monotonic() - start_time
            if feature_counts is not None:
                metrics["train/unused_feature_fraction"] = float(
                    (feature_counts == 0).float().mean()
                )
            if activity is not None:
                metrics["train/recent_dead_feature_fraction"] = float(
                    activity.dead_mask.float().mean()
                )
                metrics["train/activity_samples_seen"] = activity.samples_seen
            log(metrics)
        if step % cfg["eval_every"] == 0 or step == cfg["max_steps"]:
            validation = evaluate()
            log(validation)
            if cfg["save_best"]:
                score = validation[f"validation/{cfg['best_metric']}"]
                if not math.isfinite(score):
                    raise FloatingPointError("Non-finite validation loss")
                if best_validation is None or score < best_validation["value"]:
                    best_validation = {"metric": cfg["best_metric"], "value": score, "step": step}
                    checkpoint(output / "best.pt")
                    atomic_json(output / "best.json", best_validation)
                    log({"best/validation_loss": score, "best/step": step})
        if step % cfg["save_every"] == 0 or step == cfg["max_steps"]:
            # Keep a bounded rolling checkpoint, rather than hundreds of large SAE files.
            checkpoint(output / "last.pt")
    if base is not None and any(p.grad is not None for p in base.parameters()):
        raise RuntimeError("Frozen base unexpectedly received parameter gradients")
    if logger:
        logger.finish()


if __name__ == "__main__":
    main()
