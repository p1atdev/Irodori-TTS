"""Fit a JumpReLU dictionary and select by validation error at matched mean L0."""

import argparse
import json
import math
import os
from pathlib import Path

import torch
import wandb
from schedulefree import RAdamScheduleFree

from irodori_tts.jumprelu import JumpReLUSAE
from irodori_tts.palette_io import atomic_json, file_sha256
from irodori_tts.palette_training import BatchOrder
from irodori_tts.speaker_logging import configure_wandb_metrics
from train_speaker_inversion_sae import evaluate, load_inputs, save_weights


def make_model(config):
    spec = config["model"]
    return JumpReLUSAE(
        **{k: spec[k] for k in ("dim", "features", "initial_threshold", "bandwidth")}
    )


def train(template, out, coefficient, mode, device):
    if not 0 < coefficient < math.inf:
        raise ValueError("Invalid sparsity coefficient")
    cfg = json.loads(template.read_text())
    if cfg["model"]["num_tokens"] != 1 or cfg["train"]["optimizer"] != "RAdamScheduleFree":
        raise ValueError("Expected the single-code RAdamScheduleFree baseline")
    cfg["name"] = f"026_C256_Jump1024_l0_{coefficient:g}"
    cfg["stage"] = "speaker_code_jumprelu"
    model_cfg = cfg["model"]
    del model_cfg["k"], model_cfg["topk_scope"]
    model_cfg.update(
        activation="jumprelu", initial_threshold=0.8251562714576721, bandwidth=0.08431375026702881
    )
    cfg["evaluation"] = {
        "selection_l0_range": [30, 34],
        "test_policy": "only_after_sweep_selection",
    }
    optcfg = cfg["train"]
    optcfg.update(
        objective="embedding_mse_plus_mean_l0",
        l0_weight=coefficient,
        early_stopping_patience_evaluations=None,
        selection_metric="validation/mse within validation mean L0 [30,34]",
    )
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / "config.json", cfg)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    torch.manual_seed(optcfg["seed"])
    codes, rows = load_inputs(cfg)
    inputs = {s: codes[[r["index"] for r in rows[s]]].to(device) for s in ("train", "validation")}
    model = make_model(cfg).to(device)
    model.bias.requires_grad_(False).copy_(inputs["train"][:, 0].mean(0))
    opt = RAdamScheduleFree(
        [p for p in model.parameters() if p.requires_grad],
        lr=optcfg["learning_rate"],
        weight_decay=optcfg["weight_decay"],
        foreach=False,
    )
    order = BatchOrder(len(inputs["train"]), optcfg["seed"])
    best = None
    with (
        wandb.init(
            project=optcfg["wandb_project"], name=cfg["name"], config=cfg, mode=mode, dir=str(out)
        ) as run,
        (out / "history.jsonl").open("w") as log,
    ):
        configure_wandb_metrics(run)
        atomic_json(out / "wandb.json", {"url": run.url, "id": run.id})
        opt.train()
        for step in range(optcfg["max_steps"] + 1):
            if step:
                batch = inputs["train"][order.next(optcfg["batch_size"])]
                opt.zero_grad(set_to_none=True)
                loss = model.training_loss(batch, coefficient)
                if not loss.isfinite():
                    raise ValueError(f"Non-finite loss at step {step}")
                loss.backward()
                opt.step()
            if step % optcfg["eval_every_steps"] and step != optcfg["max_steps"]:
                continue
            opt.eval()
            model.eval()
            metrics = {"step": step}
            for split, x in inputs.items():
                scores, z = evaluate(model, x)
                counts = z.count_nonzero(1).float()
                scores.update(
                    l0_min=float(counts.min()),
                    l0_max=float(counts.max()),
                    zero_characters=int((counts == 0).sum()),
                )
                metrics.update({f"{split}/{key}": v for key, v in scores.items()})
            theta = model.log_threshold.detach().exp()
            if not (torch.isfinite(theta).all() and (theta > 0).all()):
                raise ValueError("Invalid threshold")
            metrics["threshold/mean"] = float(theta.mean())
            val_mse = metrics["validation/mse"]
            val_l0 = metrics["validation/nonzero_per_character"]
            if (
                step > 0
                and 30 <= val_l0 <= 34
                and (best is None or val_mse < best["validation/mse"])
            ):
                save_weights(out / "best.safetensors", model, cfg, step)
                best = dict(metrics)
            print(json.dumps(metrics), file=log, flush=True)
            run.log(metrics, step=step)
            if step < optcfg["max_steps"]:
                model.train()
                opt.train()
        save_weights(out / "last.safetensors", model, cfg, step)
        atomic_json(
            out / "results.json",
            {
                "best": best,
                "best_sha256": file_sha256(out / "best.safetensors") if best else None,
                "last": metrics,
                "wandb_url": run.url,
            },
        )
        print(coefficient, "best", best, "final", val_l0, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--template", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--l0-weight", type=float, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--wandb-mode", default="online", choices=("disabled", "offline", "online"))
    a = p.parse_args()
    train(a.template, a.output.resolve(), a.l0_weight, a.wandb_mode, a.device)
