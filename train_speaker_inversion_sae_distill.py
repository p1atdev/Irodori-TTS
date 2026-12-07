"""Train a shared speaker-inversion SAE against the frozen TTS velocity field."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
from pathlib import Path

import torch
import wandb
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from schedulefree import RAdamScheduleFree
from torch.nn import functional as F

from irodori_tts.palette_io import atomic_json, file_sha256, write_jsonl
from irodori_tts.palette_training import BatchOrder
from irodori_tts.speaker_bank_training import (
    SpeakerDataset,
    fixed_evaluation_noise,
    noisy_speaker_latents,
    predict_speaker_velocity,
    utterance_mse,
)
from irodori_tts.speaker_logging import configure_wandb_metrics
from train_speaker_inversion import load_teacher
from train_speaker_inversion_sae import create_model, evaluate, load_inputs, save_weights


@torch.no_grad()
def evaluate_voices(base, dataset, rows, original, reconstructions, cfg, *, split, limit=None):
    """Use the same utterances, noise and times for every model. Weight speakers equally."""
    pairs = []
    for speaker, row in enumerate(rows):
        group = dataset.splits[split][dataset.name_to_index[row["character_group"]]]
        group = sorted(group, key=lambda i: dataset.rows[i]["sample_id"])
        pairs.extend((speaker, i) for i in group[:limit])
    totals = {
        k: torch.zeros(len(rows), 2, dtype=torch.float64) for k in ["original", *reconstructions]
    }
    counts = torch.zeros(len(rows), dtype=torch.long)
    for start in range(0, len(pairs), cfg["eval_batch_size"]):
        speakers, indices = zip(*pairs[start : start + cfg["eval_batch_size"]], strict=True)
        speaker_ids = torch.tensor(speakers)
        counts.index_add_(0, speaker_ids, torch.ones_like(speaker_ids))
        batch = dataset.batch(indices, base)
        for j, value in enumerate(cfg["eval_timesteps"]):
            t = torch.full((len(indices),), value, device=base.device)
            noise = fixed_evaluation_noise(dataset, indices, batch, cfg["seed"] + 91, j)
            xt = noisy_speaker_latents(batch, noise, t, base.dtype)
            teacher = predict_speaker_velocity(
                base, batch, original[speaker_ids].to(base.dtype), xt, t
            )
            target = noise - batch["x0"].float()
            for name in totals:
                pred = (
                    teacher
                    if name == "original"
                    else predict_speaker_velocity(
                        base, batch, reconstructions[name][speaker_ids].to(base.dtype), xt, t
                    )
                )
                values = torch.stack(
                    [
                        utterance_mse(pred, teacher, batch["x0_mask"]),
                        utterance_mse(pred, target, batch["x0_mask"]),
                    ],
                    dim=1,
                )
                totals[name].index_add_(0, speaker_ids, values.cpu().double())
    per_character, macro = {}, {}
    for name, sums in totals.items():
        scores = sums / (counts[:, None] * len(cfg["eval_timesteps"]))
        if not scores.isfinite().all():
            raise ValueError("Invalid per-character TTS score")
        per_character[name] = [
            {
                "character_group": r["character_group"],
                "utterances": int(n),
                "teacher_mse": float(v[0]),
                "fm_mse": float(v[1]),
            }
            for r, n, v in zip(rows, counts, scores, strict=True)
        ]
        macro[name] = {
            "teacher_mse": float(scores[:, 0].mean()),
            "fm_mse": float(scores[:, 1].mean()),
        }
    return {"utterances": len(pairs), "macro": macro, "by_character": per_character}


def train(config, output, device, mode):
    cfg, assessment = config["train"], config["evaluation"]
    for name in [
        "seed",
        "batch_size",
        "velocity_batch_size",
        "log_every_steps",
        "eval_every_steps",
        "max_steps",
    ]:
        if not isinstance(cfg[name], int) or cfg[name] < 1:
            raise ValueError(f"Invalid {name}")
    if (
        not 0 < cfg["velocity_batch_size"] <= cfg["batch_size"]
        or not 0 < cfg["velocity_weight"] < math.inf
    ):
        raise ValueError("Invalid distillation batch size or coefficient")
    if (
        cfg["objective"] != "embedding_mse_plus_teacher_velocity_mse"
        or cfg["optimizer"] != "RAdamScheduleFree"
        or cfg["selection_metric"] != "validation/teacher_mse"
        or cfg["auxk_weight"] != 0
    ):
        raise ValueError("Unsupported training configuration")
    if (
        assessment["selection_utterance_split"] != "validation"
        or assessment["final_utterance_split"] != "test"
        or assessment["selection_utterances_per_character"] < 1
    ):
        raise ValueError("Invalid selection or final-evaluation split")
    os.environ.update(
        IRODORI_SDPA_CUDNN="0", IRODORI_ATTENTION_BACKEND="sdpa", CUBLAS_WORKSPACE_CONFIG=":4096:8"
    )
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    bank, rows = load_inputs(config)
    bank = bank.to(device)
    inputs = {s: bank[[r["index"] for r in group]] for s, group in rows.items()}
    dataset = SpeakerDataset(config["input"]["dataset"], cache_mib=4096)
    identity = json.loads((Path(config["input"]["run"]) / "run.json").read_text())
    if dataset.pointer["training_manifest_sha256"] != identity["dataset_manifest_sha256"]:
        raise ValueError("Dataset differs from speaker inversion training")
    for split, group in rows.items():
        for r in group:
            entry = dataset.characters[dataset.name_to_index[r["character_group"]]]
            if entry["sae_split"] != split or entry["utterance_counts"] != r["utterance_counts"]:
                raise ValueError("Utterance/character split mismatch")
    base_cfg = identity["config"]
    base = load_teacher(dataset, base_cfg, device)
    if file_sha256(Path(assessment["prior_checkpoint"])) != assessment["prior_sha256"]:
        raise ValueError("Unexpected baseline weights")
    torch.manual_seed(cfg["seed"])
    joint = create_model(config).to(device)
    joint.bias.requires_grad_(False).copy_(joint.target_tokens(inputs["train"]).mean(0).flatten())
    models = {"distilled": joint, "control": copy.deepcopy(joint)}
    optimizers = {
        k: RAdamScheduleFree(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
            foreach=False,
        )
        for k, model in models.items()
    }
    order = BatchOrder(len(rows["train"]), cfg["seed"])
    rng = random.Random(cfg["seed"])
    generator = torch.Generator(device=device).manual_seed(cfg["seed"])
    # Each train character draws from its own shuffled queue of train utterances.
    train_groups = [
        dataset.splits["train"][dataset.name_to_index[r["character_group"]]] for r in rows["train"]
    ]
    queues = [[] for _ in train_groups]
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "config.json", config)
    best = dict.fromkeys(models, math.inf)
    best_steps = {}
    batch_values = []
    history = []
    with wandb.init(
        project=cfg["wandb_project"], name=config["name"], config=config, mode=mode, dir=str(output)
    ) as run:
        configure_wandb_metrics(run)
        atomic_json(output / "wandb.json", {"id": run.id, "url": run.url})
        for opt in optimizers.values():
            opt.train()
        for step in range(cfg["max_steps"] + 1):
            log = {"step": step}
            if step:
                char_ids = order.next(cfg["batch_size"])
                x = inputs["train"][char_ids]
                slots = rng.sample(range(len(char_ids)), cfg["velocity_batch_size"])
                indices = []
                for slot in slots:
                    char = char_ids[slot]
                    if not queues[char]:
                        queues[char] = train_groups[char].copy()
                        rng.shuffle(queues[char])
                    indices.append(queues[char].pop())
                batch = dataset.batch(indices, base)
                t = (
                    torch.randn(len(slots), device=device, generator=generator)
                    .sigmoid()
                    .clamp(0.001, 0.999)
                )
                noise = torch.randn(batch["x0"].shape, device=device, generator=generator)
                xt = noisy_speaker_latents(batch, noise, t, base.dtype)
                with torch.no_grad():
                    teacher = predict_speaker_velocity(base, batch, x[slots].to(base.dtype), xt, t)
                for k, model in models.items():
                    opt = optimizers[k]
                    opt.zero_grad(set_to_none=True)
                    rec, _ = model(x)
                    emb = F.mse_loss(rec, x)
                    loss = emb
                    if k == "distilled":
                        pred = predict_speaker_velocity(
                            base, batch, rec[slots].to(base.dtype), xt, t
                        )
                        dist = utterance_mse(pred, teacher, batch["x0_mask"]).mean()
                        loss = emb + cfg["velocity_weight"] * dist
                        batch_values.append(torch.stack([emb, dist, loss]).detach())
                    if not loss.isfinite():
                        raise ValueError(f"Non-finite loss at {step}")
                    loss.backward()
                    if step == 1:
                        for p in (model.encoder.weight, model.dictionary):
                            if p.grad is None or not p.grad.isfinite().all() or p.grad.norm() == 0:
                                raise ValueError(
                                    "SAE encoder and dictionary must receive gradients"
                                )
                        if any(p.grad is not None for p in base.parameters()):
                            raise ValueError("Frozen TTS received gradients")
                    opt.step()
            if batch_values and (step % cfg["log_every_steps"] == 0 or step == cfg["max_steps"]):
                means = torch.stack(batch_values).mean(0).tolist()
                log.update(
                    dict(
                        zip(
                            ("train/embedding_mse", "train/teacher_mse", "train/loss"),
                            means,
                            strict=True,
                        )
                    )
                )
                batch_values.clear()
            if step % cfg["eval_every_steps"] == 0 or step == cfg["max_steps"]:
                recon = {}
                for k, model in models.items():
                    optimizers[k].eval()
                    model.eval()
                    with torch.no_grad():
                        recon[k] = model(inputs["validation"])[0]
                measured = evaluate_voices(
                    base,
                    dataset,
                    rows["validation"],
                    inputs["validation"],
                    recon,
                    base_cfg,
                    split="validation",
                    limit=assessment["selection_utterances_per_character"],
                )
                for k, model in models.items():
                    prefix = "validation" if k == "distilled" else "control_validation"
                    log.update(
                        {f"{prefix}/{name}": val for name, val in measured["macro"][k].items()}
                    )
                    log[f"{prefix}/variance_explained"] = evaluate(model, inputs["validation"])[0][
                        "variance_explained"
                    ]
                    score = measured["macro"][k]["teacher_mse"]
                    if score < best[k]:
                        best[k], best_steps[k] = score, step
                        file = (
                            "best.safetensors" if k == "distilled" else "control_best.safetensors"
                        )
                        save_weights(output / file, model, config, step)
                    if step != cfg["max_steps"]:
                        optimizers[k].train()
                        model.train()
                history.append(log.copy())
                write_jsonl(output / "history.jsonl", history)
                print(
                    f"step {step}  teacher MSE  shared {measured['macro']['distilled']['teacher_mse']:.5f}  control {measured['macro']['control']['teacher_mse']:.5f}",
                    flush=True,
                )
            if len(log) > 1 and step != cfg["max_steps"]:
                run.log(log, step=step)
        save_weights(output / "last.safetensors", joint, config, step)
        for k, model in models.items():
            file = "best.safetensors" if k == "distilled" else "control_best.safetensors"
            model.load_state_dict(load_file(str(output / file)))
        with safe_open(assessment["prior_checkpoint"], framework="pt") as previous:
            metadata = previous.metadata()
            if metadata["bank_sha256"] != config["input"]["bank_sha256"]:
                raise ValueError("Baseline SAE was fitted to a different speaker bank")
            prior = create_model({"model": json.loads(metadata["model"])}).to(device).eval()
        prior.load_state_dict(load_file(assessment["prior_checkpoint"]))
        final_models = {**models, "prior": prior}
        summary = {
            "best_steps": best_steps,
            "selection_teacher_mse": best,
            "last_step": step,
            "splits": {},
            "wandb_url": run.url,
            "best_sha256": file_sha256(output / "best.safetensors"),
        }
        with torch.no_grad():
            for split in ("validation", "test"):
                x = inputs[split]
                rec = {k: model(x)[0] for k, model in final_models.items()}
                if joint.preserve_token_mean:
                    mu = x.mean(1, keepdim=True)
                    torch.testing.assert_close(
                        rec["distilled"].mean(1, keepdim=True), mu, atol=2e-6, rtol=1e-5
                    )
                    # K=0 uses the train residual bias and still provides the true character mean.
                    rec["mean_with_fixed_residual"] = joint.decode(
                        x.new_zeros((len(x), joint.config["features"])), mu
                    )
                    rec["original_residual_with_prior_mean"] = (
                        x - mu + rec["prior"].mean(1, keepdim=True)
                    )
                voices = evaluate_voices(
                    base, dataset, rows[split], inputs[split], rec, base_cfg, split="test"
                )
                atomic_json(output / f"{split}_voices.json", voices["by_character"])
                emb = {k: evaluate(model, inputs[split])[0] for k, model in final_models.items()}
                summary["splits"][split] = {
                    "characters": len(rows[split]),
                    "utterances": voices["utterances"],
                    "voice": voices["macro"],
                    "embedding": emb,
                }
            codes = joint.encode(bank)
            if (
                (codes < 0).any()
                or ((codes > 0).sum(1) > config["model"]["k"]).any()
                or not codes.isfinite().all()
            ):
                raise ValueError("Invalid exported sparse codes")
            export = {"codes": codes.cpu().contiguous()}
            if joint.preserve_token_mean:
                means = bank.mean(1, keepdim=True)
                export["token_means"] = means.cpu().contiguous()
                torch.testing.assert_close(
                    joint.decode(codes, means).mean(1, keepdim=True), means, atol=2e-6, rtol=1e-5
                )
            save_file(
                export,
                str(output / "codes.safetensors"),
                metadata={"row_order": "input_bank_index", "best_sha256": summary["best_sha256"]},
            )
        for k, v in summary["splits"]["test"]["voice"].items():
            log.update({f"test/{k}_{m}": s for m, s in v.items()})
        run.log(log, step=step)
        atomic_json(output / "results.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/speaker_inversion_sae_distill_011.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--wandb-mode", default="online", choices=("online", "offline", "disabled"))
    args = parser.parse_args()
    train(json.loads(args.config.read_text()), args.output.resolve(), args.device, args.wandb_mode)
