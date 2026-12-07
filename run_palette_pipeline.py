"""Run Resampler -> complete feature cache -> SAE, with SSD logs and status.

Launch under a process manager for background execution. Configs are copied at
startup; an existing pipeline status is never overwritten by a new invocation.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from irodori_tts.palette_io import atomic_json, configure_cache, require_space


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-root")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--resampler-config", type=Path, default=Path("configs/palette_resampler.yaml")
    )
    parser.add_argument("--sae-config", type=Path, default=Path("configs/palette_sae.yaml"))
    args = parser.parse_args()
    root = configure_cache(args.cache_root)
    require_space(root, extra_bytes=3 * 1024**3)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also prevents two launchers from sharing outputs.
    with (output / "pipeline.lock").open("x") as handle:
        handle.write(f"{os.getpid()}\n")
    state = {
        "pid": os.getpid(),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "output": str(output),
        "cache_root": str(root),
        "status": "starting",
        "completed_stages": [],
    }

    def update(**values):
        state.update(values, updated_at=datetime.now(timezone.utc).isoformat())
        atomic_json(output / "status.json", state)
        print(state["updated_at"], state["status"], state.get("stage", ""), flush=True)

    update()
    try:
        shutil.copy2(args.resampler_config, output / "resampler.yaml")
        shutil.copy2(args.sae_config, output / "sae.yaml")
        env = os.environ.copy()
        env.update(
            WANDB_MODE="online",
            WANDB_RUN_GROUP=output.name,
            WANDB_CACHE_DIR=str(root / "wandb" / "cache"),
            WANDB_DATA_DIR=str(root / "wandb" / "data"),
        )
        workspace = Path(__file__).resolve().parent
        common = ["--cache-root", str(root), "--device", args.device]
        stages = [
            (
                "resampler",
                [
                    "train_palette.py",
                    "--config",
                    str(output / "resampler.yaml"),
                    "--output",
                    str(output / "resampler"),
                ],
            ),
            (
                "features",
                [
                    "prepare_palette_cache.py",
                    "features",
                    "--resampler",
                    str(output / "resampler" / "last.pt"),
                    "--feature-pointer",
                    str(output / "features.json"),
                ],
            ),
            (
                "sae",
                [
                    "train_palette.py",
                    "--config",
                    str(output / "sae.yaml"),
                    "--output",
                    str(output / "sae"),
                    "--feature-pointer",
                    str(output / "features.json"),
                ],
            ),
        ]
        for stage, arguments in stages:
            command = [sys.executable, "-u", *arguments, *common]
            log = output / f"{stage}.log"
            update(status="running", stage=stage, command=command, log=str(log))
            with log.open("x") as handle:
                subprocess.run(
                    command,
                    cwd=workspace,
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            state["completed_stages"].append(stage)
            update()
    except Exception as error:
        update(status="failed", error=str(error))
        raise
    update(status="complete", stage="complete")


if __name__ == "__main__":
    main()
