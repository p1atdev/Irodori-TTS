"""Benchmark Resampler training with real cached data and bounded GPU memory.

Each case runs in a fresh process. Timings include SSD reads, padding, device
copies, teacher/student forwards, backward, clipping, and optimizer updates.
Model loading, warmup, evaluation, and checkpoint saves are excluded.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from irodori_tts.palette_io import atomic_json, cache_root


def run_case(args):
    import gc
    import time

    from irodori_tts.palette_io import configure_cache

    root = configure_cache(args.cache_root)
    import torch
    import yaml
    from safetensors import safe_open
    from schedulefree import RAdamScheduleFree

    from irodori_tts.palette import VoiceResampler
    from irodori_tts.palette_runtime import load_base
    from irodori_tts.palette_training import BatchOrder, PaletteDataset, resampler_loss

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    torch.cuda.set_device(args.device)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.set_float32_matmul_precision("high")
    config = yaml.safe_load(args.config.read_text())
    if config["stage"] != "resampler":
        raise ValueError("This benchmark measures the Resampler stage")
    cfg = config["train"]
    torch.manual_seed(cfg["seed"])
    model = VoiceResampler(**config["model"]).to(args.device)
    assets = json.loads((root / "models.json").read_text())
    base, _ = load_base(assets["base"]["path"], args.device, cfg["precision"])
    for name in ("pretrained_text_backbone", "text_encoder", "caption_encoder", "speaker_encoder"):
        setattr(base, name, None)
    base.set_gradient_checkpointing(args.checkpointing == "on")
    dataset = PaletteDataset(root, "resampler", "train")
    if dataset.pointer["settings"]["base"] != assets["base"]["sha256"]:
        raise ValueError("Base and cache do not match")
    optimizer = RAdamScheduleFree(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"], foreach=False
    )
    optimizer.train()
    model.train()
    gc.collect()
    torch.cuda.empty_cache()

    # Include each independent maximum so the padded stress batch reaches all
    # actual sequence-length bounds, instead of extrapolating from a short clip.
    maxima = {"x0": (-1, 0), "text_state": (-1, 0), "speaker_state": (-1, 0)}
    for i, row in enumerate(dataset.rows):
        for path_key, names in (
            ("pseudo_path", ("x0", "text_state")),
            ("reference_path", ("speaker_state",)),
        ):
            with safe_open(root / row[path_key], framework="pt") as handle:
                for name in names:
                    length = handle.get_slice(name).get_shape()[0]
                    if length > maxima[name][0]:
                        maxima[name] = (length, i)
    worst = [item[1] for item in maxima.values()]
    stress_indices = (worst * ((args.batch_size + len(worst) - 1) // len(worst)))[: args.batch_size]

    def update(indices):
        optimizer.zero_grad(set_to_none=True)
        batch = dataset.batch(indices, args.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["precision"] == "bf16"):
            loss, values, _ = resampler_loss(model, base, batch, cfg)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True
        )
        if float(norm) == 0:
            raise RuntimeError("Zero gradient")
        optimizer.step()
        # Match the training loop's scalar metric synchronizations.
        return {key: float(value) for key, value in values.items()}

    result = {
        "batch_size": args.batch_size,
        "gradient_checkpointing": args.checkpointing == "on",
        "gradient_accumulation_steps": 1,
        "warmup_updates": args.warmup_steps,
        "measured_pairs": args.samples,
        "model_config": config["model"],
        "train_config": {
            **cfg,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": 1,
            "gradient_checkpointing": args.checkpointing == "on",
        },
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "device_total_gib": torch.cuda.get_device_properties(args.device).total_memory / 1024**3,
        "cache_key": dataset.pointer["key"],
        "base_sha256": assets["base"]["sha256"],
        "max_sequence_lengths": {key: value[0] for key, value in maxima.items()},
    }
    phase = "warmup"
    try:
        order = BatchOrder(len(dataset), cfg["seed"] + 19)
        for _ in range(args.warmup_steps):
            update(order.next(args.batch_size))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        order = BatchOrder(len(dataset), cfg["seed"])
        phase = "measurement"
        start = time.perf_counter()
        for _ in range(args.samples // args.batch_size):
            values = update(order.next(args.batch_size))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        result.update(
            status="ok",
            measured_updates=args.samples // args.batch_size,
            seconds=elapsed,
            seconds_per_update=elapsed / (args.samples // args.batch_size),
            pairs_per_second=args.samples / elapsed,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
            last_metrics=values,
        )
        phase = "maximum_length_stress"
        torch.cuda.reset_peak_memory_stats()
        update(stress_indices)
        torch.cuda.synchronize()
        result.update(
            stress_peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
            stress_peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
            frozen_base_gradients_absent=all(p.grad is None for p in base.parameters()),
        )
    except torch.OutOfMemoryError:
        result.update(
            status="oom",
            failed_phase=phase,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/palette_resampler.yaml"))
    parser.add_argument("--cache-root")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    parser.add_argument("--checkpointing", choices=["on", "off", "both"], default="both")
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--memory-fraction", type=float, default=0.9)
    parser.add_argument("--output", type=Path, default=Path("data/palette/batch_sweep.json"))
    parser.add_argument("--batch-size", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    sizes = [args.batch_size] if args.worker else args.batch_sizes
    if (
        any(size is None or size < 1 or args.samples % size for size in sizes)
        or args.samples < 1
        or args.warmup_steps < 5
        or not 0 < args.memory_fraction <= 1
    ):
        parser.error(
            "Use positive batch sizes dividing --samples, >=5 warmup steps, and a memory fraction in (0,1]"
        )
    if args.worker:
        if args.checkpointing == "both":
            parser.error("Worker needs on/off checkpointing")
        print(json.dumps(run_case(args)), flush=True)
        return
    modes = ["on", "off"] if args.checkpointing == "both" else [args.checkpointing]
    report = {
        "config": str(args.config.resolve()),
        "samples_per_case": args.samples,
        "warmup_steps": args.warmup_steps,
        "memory_fraction": args.memory_fraction,
        "timing_scope": "Training loop including SSD loads and optimizer; CUDA synchronized. Excludes startup, warmup, evaluation, and saving.",
        "comparability": "Each case measures the same shuffled prefix of real training pairs; grouping and diffusion RNG differ. This is a speed/memory test, not a convergence comparison.",
        "cases": [],
    }
    for size in args.batch_sizes:
        for mode in modes:
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--config",
                str(args.config),
                "--cache-root",
                str(cache_root(args.cache_root)),
                "--device",
                args.device,
                "--batch-size",
                str(size),
                "--checkpointing",
                mode,
                "--samples",
                str(args.samples),
                "--warmup-steps",
                str(args.warmup_steps),
                "--memory-fraction",
                str(args.memory_fraction),
            ]
            child = subprocess.run(command, capture_output=True, text=True)
            if child.returncode:
                sys.stderr.write(child.stderr)
                raise RuntimeError(f"Benchmark worker failed: batch={size}, checkpointing={mode}")
            result = json.loads(child.stdout.splitlines()[-1])
            report["cases"].append(result)
            atomic_json(args.output, report)
            print(
                json.dumps(
                    {
                        key: result[key]
                        for key in (
                            "batch_size",
                            "gradient_checkpointing",
                            "status",
                            "pairs_per_second",
                            "seconds_per_update",
                            "stress_peak_allocated_gib",
                            "stress_peak_reserved_gib",
                            "failed_phase",
                        )
                        if key in result
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
