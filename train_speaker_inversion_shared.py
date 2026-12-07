"""Fit per-character codes and a shared linear map directly on frozen-TTS audio losses."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from irodori_tts.palette_io import atomic_json, file_sha256, fingerprint, read_jsonl
from irodori_tts.speaker_bank_training import (
    CharacterSampler,
    SpeakerDataset,
    atomic_torch_save,
    evaluate_character,
    speaker_losses,
)
from irodori_tts.speaker_logging import configure_wandb_metrics
from train_speaker_inversion import load_teacher, mean_metrics, validate_config


class SharedSpeakerBank(nn.Module):
    def __init__(self, count, cfg, frozen_basis=None):
        super().__init__()
        rank = cfg["code_dim"]
        rng = torch.Generator().manual_seed(cfg["seed"])
        shape = (cfg["tokens"], rank, cfg["speaker_dim"])
        if frozen_basis is None:
            self.basis = nn.Parameter(torch.randn(shape, generator=rng) / math.sqrt(rank))
        else:
            if frozen_basis.shape != shape or not torch.isfinite(frozen_basis).all():
                raise ValueError("Frozen basis does not match configuration")
            self.register_buffer("basis", frozen_basis)
        self.codes = nn.ParameterList(
            [nn.Parameter(torch.randn(rank, generator=rng) * cfg["init_std"]) for _ in range(count)]
        )

    def forward(self, indices):
        codes = torch.stack([self.codes[i] for i in indices])
        return torch.einsum("br,trd->btd", codes, self.basis)


def train(args):
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    cfg = json.loads(args.config.read_text())
    validate_config(cfg)
    if cfg["code_dim"] <= 0 or cfg["basis_learning_rate"] <= 0:
        raise ValueError("Code dimension and basis learning rate must be positive")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    os.environ.update(
        IRODORI_SDPA_CUDNN="0", IRODORI_ATTENTION_BACKEND="sdpa", CUBLAS_WORKSPACE_CONFIG=":4096:8"
    )
    torch.use_deterministic_algorithms(cfg["deterministic"])
    torch.manual_seed(cfg["seed"])
    names = [r["character_group"] for r in read_jsonl(args.characters)]
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected a nonempty, unique character selection")
    dataset = SpeakerDataset(args.dataset, names, cfg["tensor_cache_mib"])
    run_info = {
        "config": cfg,
        "characters": dataset.characters,
        "dataset_manifest_sha256": dataset.pointer["training_manifest_sha256"],
        "frozen_basis_sha256": file_sha256(args.frozen_basis) if args.frozen_basis else None,
    }
    checkpoint = out / "trainer_last.pt"
    if (out / "run.json").exists():
        if not args.resume or json.loads((out / "run.json").read_text()) != run_info:
            raise ValueError("Existing run requires matching inputs and --resume")
    atomic_json(out / "run.json", run_info)
    frozen = load_file(args.frozen_basis)["W"] if args.frozen_basis else None
    base = load_teacher(dataset, cfg, "cuda")
    bank = SharedSpeakerBank(len(names), cfg, frozen).to(base.device)
    groups = [{"params": bank.codes.parameters(), "lr": cfg["learning_rate"]}]
    if frozen is None:
        groups.append({"params": [bank.basis], "lr": cfg["basis_learning_rate"]})
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    sampler = CharacterSampler(dataset.splits["train"], cfg["seed"])
    rng = torch.Generator(device=base.device).manual_seed(cfg["seed"] + 1)
    step, best, best_step = 0, float("inf"), 0
    if args.resume:
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["identity"] != fingerprint(run_info):
            raise ValueError("Checkpoint identity mismatch")
        bank.load_state_dict(state["bank"])
        opt.load_state_dict(state["optimizer"])
        sampler.load_state_dict(state["sampler"])
        rng.set_state(state["noise"])
        step, best, best_step = state["step"], state["best"], state["best_step"]

    def save_factors(filename):
        path = out / filename
        tmp = path.with_suffix(".tmp")
        save_file(
            {"C": torch.stack(list(bank.codes)).detach().cpu(), "W": bank.basis.detach().cpu()},
            str(tmp),
            metadata={"run": fingerprint(run_info), "character_mapping": "run.json"},
        )
        tmp.replace(path)

    run = None
    if args.wandb_mode != "disabled":
        import wandb

        wandb_path = out / "wandb.json"
        run_id = (
            json.loads(wandb_path.read_text())["id"]
            if args.resume and wandb_path.exists()
            else None
        )
        run = wandb.init(
            project=cfg["wandb_project"],
            name=out.parent.name + "-" + out.name,
            dir=str(out),
            mode=args.wandb_mode,
            config=run_info["config"],
            id=run_id,
            resume="allow" if run_id else None,
        )
        atomic_json(wandb_path, {"id": run.id, "url": run.url})
        configure_wandb_metrics(run)

    @torch.no_grad()
    def validate():
        nonlocal best, best_step
        embeddings = bank(range(len(names)))
        metrics = mean_metrics(
            [evaluate_character(base, dataset, i, emb, cfg) for i, emb in enumerate(embeddings)]
        )
        if metrics["loss"] < best:
            best, best_step = metrics["loss"], step
            save_factors("best.safetensors")
        record = {"step": step, "updates": min(sampler.updates), **metrics, "best_step": best_step}
        with (out / "validation.jsonl").open("a") as f:
            print(json.dumps(record), file=f)
        print(json.dumps(record), flush=True)
        atomic_torch_save(
            checkpoint,
            {
                "identity": fingerprint(run_info),
                "bank": bank.state_dict(),
                "optimizer": opt.state_dict(),
                "sampler": sampler.state_dict(),
                "noise": rng.get_state(),
                "step": step,
                "best": best,
                "best_step": best_step,
            },
        )
        return {f"validation/{k}": v for k, v in metrics.items()}

    target = cfg["updates_per_character"]
    try:
        if not args.resume:
            metrics = validate()
            if run:
                run.log({"step": 0, **metrics}, step=0)
        while min(sampler.updates) < target:
            chosen, indices, _ = sampler.next(
                cfg["characters_per_batch"], cfg["utterances_per_character"], target
            )
            opt.zero_grad(set_to_none=True)
            speaker = bank(chosen).repeat_interleave(cfg["utterances_per_character"], dim=0)
            values = speaker_losses(
                base, dataset.batch(indices, base), speaker.to(base.dtype), cfg, generator=rng
            )
            loss = values["loss"].reshape(len(chosen), -1).mean(1).sum()
            loss.backward()
            for i in chosen:
                nn.utils.clip_grad_norm_(
                    [bank.codes[i]], cfg["gradient_clip"], error_if_nonfinite=True
                )
            if frozen is None:
                bank.basis.grad.div_(len(chosen))
                nn.utils.clip_grad_norm_(
                    [bank.basis], cfg["gradient_clip"], error_if_nonfinite=True
                )
            opt.step()
            step += 1
            for i in chosen:
                sampler.updates[i] += 1
            metrics = {}
            if step % cfg["log_every_steps"] == 0:
                metrics["train/loss"] = float(loss.detach()) / len(chosen)
            if not sampler.character_order and (
                min(sampler.updates) % cfg["eval_every_updates"] == 0
                or min(sampler.updates) == target
            ):
                metrics.update(validate())
            if run and metrics:
                run.log({"step": step, **metrics}, step=step)
        if frozen is not None:
            torch.testing.assert_close(bank.basis.cpu(), frozen, rtol=0, atol=0)
        assert all(p.grad is None for p in base.parameters())
        save_factors("last.safetensors")
        atomic_json(
            out / "summary.json",
            {
                "step": step,
                "updates": sampler.updates,
                "best_step": best_step,
                "best_validation_loss": best,
                "trainable_parameters": sum(
                    p.numel() for p in bank.parameters() if p.requires_grad
                ),
                "frozen_tts": True,
            },
        )
    finally:
        if run:
            run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("data/speaker_inversion/dataset_v1"))
    parser.add_argument("--characters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-basis", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    train(parser.parse_args())
