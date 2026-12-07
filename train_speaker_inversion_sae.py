"""Fit a global Top-K SAE to a frozen character embedding bank."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import wandb
from safetensors.torch import load_file, save_file
from schedulefree import RAdamScheduleFree
from torch.nn import functional as F

from irodori_tts.palette import TopKSAE
from irodori_tts.palette_io import atomic_json, file_sha256, read_jsonl, write_jsonl
from irodori_tts.palette_training import BatchOrder
from irodori_tts.speaker_logging import configure_wandb_metrics


def load_inputs(config):
    spec = config["input"]
    root = Path(spec["run"])
    bank = root / spec["bank"]
    if file_sha256(bank) != spec["bank_sha256"]:
        raise ValueError("Speaker bank hash differs from the configuration")
    embeddings = load_file(str(bank))[spec["tensor_key"]]
    characters = read_jsonl(root / "characters.jsonl")
    model = config["model"]
    if embeddings.shape != (len(characters), model["num_tokens"], model["dim"]):
        raise ValueError("Unexpected speaker bank shape")
    rows = {split: read_jsonl(root / name) for split, name in spec["split_manifests"].items()}
    seen = set()
    for split, group in rows.items():
        for row in group:
            index = row["index"]
            if not 0 <= index < len(characters) or index in seen:
                raise ValueError("Invalid or repeated bank index")
            original = characters[index]
            for key in ("index", "character_group", "source", "sae_split"):
                if row[key] != original[key]:
                    raise ValueError(f"Manifest disagrees with bank mapping at {index}")
            if row["sae_split"] != split:
                raise ValueError("Character assigned to the wrong SAE split")
            seen.add(index)
    if len(seen) != len(characters) or len({r["character_group"] for r in characters}) != len(seen):
        raise ValueError("Incomplete or duplicated character mapping")
    return embeddings, rows


def create_model(config):
    model = config["model"]
    return TopKSAE(
        **{key: model[key] for key in ("dim", "num_tokens", "features", "k")},
        preserve_token_mean=model.get("preserve_token_mean", False),
    )


@torch.no_grad()
def evaluate(model, inputs):
    reconstructed, codes = model(inputs)
    mse = F.mse_loss(reconstructed, inputs)
    energy = (model.target_tokens(inputs).flatten(1) - model.bias).square().mean()
    relative = (mse / energy).item()
    if not torch.isfinite(reconstructed).all() or not torch.isfinite(codes).all():
        raise ValueError("Non-finite SAE evaluation")
    return {
        "mse": mse.item(),
        "relative_squared_error_to_train_mean": relative,
        "variance_explained": 1 - relative,
        "active_features": int((codes > 0).any(dim=0).sum()),
        "nonzero_per_character": float((codes > 0).sum(dim=1).float().mean()),
    }, codes.cpu()


def save_weights(path, model, config, step):
    temporary = path.with_suffix(".tmp")
    state = {key: tensor.detach().cpu().contiguous() for key, tensor in model.state_dict().items()}
    save_file(
        state,
        str(temporary),
        metadata={
            "model": json.dumps(model.config),
            "step": str(step),
            "bank_sha256": config["input"]["bank_sha256"],
            "parameter_mode": "eval",
        },
    )
    temporary.replace(path)


def pca_baselines(inputs):
    flat = {key: value.cpu().flatten(1).double() for key, value in inputs.items()}
    center = flat["train"].mean(dim=0)
    train = flat["train"] - center
    eigenvalues, vectors = torch.linalg.eigh(train @ train.T)
    keep = eigenvalues > eigenvalues.max() * 1e-12
    basis = (vectors[:, keep].flip([1])[:, :512].T @ train) / eigenvalues[keep].flip([0])[
        :512, None
    ].sqrt()
    result = {}
    for split, x in flat.items():
        centered = x - center
        projections = centered @ basis.T
        result[split] = {"train_mean": 0.0}
        for k in (8, 512):
            result[split][f"train_pca_{k}"] = float(
                projections[:, :k].square().sum() / centered.square().sum()
            )
    return result


def feature_diagnostics(codes, rows):
    active = codes > 0
    sources = sorted({row["source"] for row in rows})
    counts = active.sum(0)
    per_source = {}
    for source in sources:
        mask = torch.tensor([row["source"] == source for row in rows])
        per_source[source] = (active[mask].sum(0).tolist(), float(mask.float().mean()))
    features = []
    for feature, total in enumerate(counts.tolist()):
        source_counts = {s: vals[0][feature] for s, vals in per_source.items()}
        features.append(
            {
                "feature": feature,
                "distinct_characters": total,
                "source_counts": source_counts,
                "source_enrichment": {
                    s: (n / total) / per_source[s][1] if total else None
                    for s, n in source_counts.items()
                },
            }
        )
    return features


def train(config, output, device, wandb_mode, *, validation_only=False):
    torch.set_num_threads(4)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    cfg = config["train"]
    if (
        cfg["optimizer"] != "RAdamScheduleFree"
        or cfg["objective"] != "embedding_mse"
        or cfg["auxk_weight"] != 0
    ):
        raise ValueError("This trainer implements RAdamScheduleFree and embedding MSE")
    torch.manual_seed(cfg["seed"])
    embeddings, rows = load_inputs(config)
    if validation_only:
        rows = {split: rows[split] for split in ("train", "validation")}
    inputs = {s: embeddings[[r["index"] for r in group]].to(device) for s, group in rows.items()}
    model = create_model(config).to(device)
    train_mean = model.target_tokens(inputs["train"]).mean(0).flatten()
    model.bias.requires_grad_(False).copy_(train_mean)
    optimizer = RAdamScheduleFree(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        foreach=False,
    )
    order = BatchOrder(len(rows["train"]), cfg["seed"])
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "config.json", config)
    with wandb.init(
        project=cfg["wandb_project"],
        name=config["name"],
        config=config,
        mode=wandb_mode,
        dir=str(output),
    ) as run:
        configure_wandb_metrics(run)
        atomic_json(output / "wandb.json", {"id": run.id, "url": run.url})
        best, best_step, stale = float("inf"), 0, 0
        history = []
        optimizer.train()
        for step in range(cfg["max_steps"] + 1):
            if step:
                batch = inputs["train"][order.next(cfg["batch_size"])]
                optimizer.zero_grad(set_to_none=True)
                reconstructed, _ = model(batch)
                loss = F.mse_loss(reconstructed, batch)
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite reconstruction loss at step {step}")
                loss.backward()
                optimizer.step()
            if step % cfg["eval_every_steps"] and step != cfg["max_steps"]:
                continue
            optimizer.eval()
            model.eval()
            metrics = {"step": step}
            for split in ("train", "validation"):
                values, _ = evaluate(model, inputs[split])
                metrics.update({f"{split}/{k}": v for k, v in values.items()})
            score = metrics[cfg["selection_metric"]]
            if score < best:
                best, best_step, stale = score, step, 0
                save_weights(output / "best.safetensors", model, config, step)
            else:
                stale += 1
            metrics["best_step"] = best_step
            history.append(metrics)
            write_jsonl(output / "history.jsonl", history)
            run.log(metrics)
            print(
                f"step {step}: train R²={metrics['train/variance_explained']:.4f}, validation R²={1 - score:.4f}, best step {best_step}",
                flush=True,
            )
            if step == cfg["max_steps"] or stale >= cfg["early_stopping_patience_evaluations"]:
                break
            model.train()
            optimizer.train()

        save_weights(output / "last.safetensors", model, config, step)
        model.load_state_dict(load_file(str(output / "best.safetensors")))
        if not torch.equal(model.bias, train_mean):
            raise ValueError("Fixed training mean changed")
        baselines = pca_baselines({key: model.target_tokens(x) for key, x in inputs.items()})
        results, all_diagnostics = {}, {}
        split_codes_by_name = {}
        for split, x in inputs.items():
            results[split], split_codes = evaluate(model, x)
            if (split_codes < 0).any() or ((split_codes > 0).sum(1) > model.config["k"]).any():
                raise ValueError("Invalid sparse codes")
            split_codes_by_name[split] = split_codes
            all_diagnostics[split] = feature_diagnostics(split_codes, rows[split])
        if abs(results["validation"]["relative_squared_error_to_train_mean"] - best) > 1e-6:
            raise ValueError("Reloaded checkpoint does not reproduce selection metric")
        if validation_only:
            if model.preserve_token_mean:
                split_codes_by_name.update(
                    {f"{s}_token_means": x.mean(1, keepdim=True).cpu() for s, x in inputs.items()}
                )
            save_file(
                split_codes_by_name,
                str(output / "split_codes.safetensors"),
                metadata={
                    "row_order": "split_manifest",
                    "best_sha256": file_sha256(output / "best.safetensors"),
                },
            )
        else:
            codes = torch.empty(len(embeddings), config["model"]["features"])
            for split, values in split_codes_by_name.items():
                codes[[r["index"] for r in rows[split]]] = values
            export = {"codes": codes}
            if model.preserve_token_mean:
                export["token_means"] = embeddings.mean(1, keepdim=True)
            save_file(
                export,
                str(output / "codes.safetensors"),
                metadata={
                    "row_order": "input_bank_index",
                    "best_sha256": file_sha256(output / "best.safetensors"),
                },
            )
        atomic_json(output / "feature_diagnostics.json", all_diagnostics)
        summary = {
            "optimizer": cfg["optimizer"],
            "learning_rate": cfg["learning_rate"],
            "last_step": step,
            "best_step": best_step,
            "early_stopped": step < cfg["max_steps"],
            "split_counts": {s: len(group) for s, group in rows.items()},
            "selected_metrics": results,
            "baseline_variance_explained": baselines,
            "best_sha256": file_sha256(output / "best.safetensors"),
            "wandb_url": run.url,
        }
        run.log(
            {
                "step": step,
                "selected_step": best_step,
                **{f"test/{k}": v for k, v in results.get("test", {}).items()},
                **{
                    f"baseline/{s}_{k}_variance_explained": v
                    for s, group in baselines.items()
                    for k, v in group.items()
                },
            }
        )
        atomic_json(output / "results.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/speaker_inversion_sae_008.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Evaluate train and validation during configuration comparisons.",
    )
    args = parser.parse_args()
    train(
        json.loads(args.config.read_text()),
        args.output.resolve(),
        args.device,
        args.wandb_mode,
        validation_only=args.validation_only,
    )


if __name__ == "__main__":
    main()
