"""Evaluate final Palette adapters, feature use, and independent same-character clips.

No training or dataset mutation. Evaluation uses fp32 adapters, matching
infer_palette.py, and the run's immutable feature-cache pointer.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from irodori_tts.palette_io import (
    atomic_json,
    configure_cache,
    file_sha256,
    fingerprint,
    read_jsonl,
    safe_relative,
    write_jsonl,
)
from irodori_tts.palette_runtime import (
    duration_log_frames,
    encode_reference,
    load_adapter,
    load_base,
    velocity,
)
from irodori_tts.palette_training import PaletteDataset
from prepare_palette_dataset import canonical_character, decode_audio, normalized_label


def distribution(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p10": float(np.quantile(values, 0.1)),
        "p90": float(np.quantile(values, 0.9)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def reconstruction_metrics(x, reconstructed, features, train_mean, bias):
    error = (reconstructed - x).square()
    sse = error.sum().double()
    denominator = (x - train_mean).square().sum().double()
    counts = (features > 0).sum(0)
    return {
        "clips": len(x),
        "mse": error.mean().item(),
        "summary_token_mse": error[:, :768].mean().item(),
        "variance_recovered_train_mean": (1 - sse / denominator).item(),
        "variance_recovered_split_mean": (1 - sse / (x - x.mean(0)).square().sum()).item(),
        "bias_centered_nmse": (sse / (x - bias).square().sum()).item(),
        "raw_energy_recovered": (1 - sse / x.square().sum()).item(),
        "cosine": distribution(F.cosine_similarity(x, reconstructed).numpy()),
        "active_per_clip": distribution((features > 0).sum(1).numpy()),
        "used_features": int((counts > 0).sum()),
        "unused_features": int((counts == 0).sum()),
        "unused_fraction": (counts == 0).float().mean().item(),
        "one_hit_features": int((counts == 1).sum()),
        "one_to_four_hit_features": int(((counts >= 1) & (counts <= 4)).sum()),
        "hits_among_used": distribution(counts[counts > 0].numpy()),
    }


def select_alternates(dataset_dir, preview_dir):
    rules = json.loads(Path("configs/palette_characters.json").read_text())
    selected = {r["character_group"]: r for r in read_jsonl(dataset_dir / "manifest.jsonl")}
    options = defaultdict(list)
    for source in ("eroge_v2", "arknights", "fgo", "genshin"):
        for row in read_jsonl(preview_dir / source / "manifest.jsonl"):
            identity = canonical_character(source, row["metadata"], rules)
            if identity is None or identity[0] not in selected:
                continue
            anchor = selected[identity[0]]
            same_id = row["source_key"] == anchor["source_key"]
            if source == "genshin":
                same_id |= row["metadata"]["id"] == anchor["metadata"]["id"]
            if (
                same_id
                or normalized_label(row["transcript"]) == normalized_label(anchor["transcript"])
                or row["sha256"] in (anchor["sha256"], anchor["original_sha256"])
                or not 2 <= row["duration_seconds"] <= 20
                or row["peak_abs"] >= 0.999999
            ):
                continue
            options[identity[0]].append(
                {
                    **row,
                    "character_group": identity[0],
                    "anchor_id": anchor["sample_id"],
                    "anchor_split": anchor["split"],
                    "audio_path": str((preview_dir / row["audio_path"]).resolve()),
                }
            )
    # One independent utterance per character; selection does not inspect activations.
    return [sorted(options[key], key=lambda r: r["sample_id"])[0] for key in sorted(options)]


def compare_characters(rows, features, tokens, alternates, alt_features, alt_tokens, device):
    index = {r["sample_id"]: i for i, r in enumerate(rows)}
    f, a = features.to(device), alt_features.to(device)
    shared = ((a > 0).float() @ (f > 0).float().T).cpu().numpy()
    reference_l0 = (f > 0).sum(1).cpu().numpy()
    alternate_l0 = (a > 0).sum(1).cpu().numpy()
    cosine = (F.normalize(a, dim=1) @ F.normalize(f, dim=1).T).cpu().numpy()
    token_cosine = (F.normalize(alt_tokens, dim=1) @ F.normalize(tokens, dim=1).T).numpy()
    records = []
    for i, row in enumerate(alternates):
        anchor = index[row["anchor_id"]]
        gallery = [
            j
            for j, r in enumerate(rows)
            if r["source"] == row["source"] and r["split"] == row["anchor_split"]
        ]
        negatives = [j for j in gallery if j != anchor]
        positive = cosine[i, anchor]
        wins = int((cosine[i, negatives] > positive).sum())
        ties = int((cosine[i, negatives] == positive).sum())
        intersection = float(shared[i, anchor])
        records.append(
            {
                "character_group": row["character_group"],
                "source": row["source"],
                "split": row["anchor_split"],
                "anchor_id": row["anchor_id"],
                "alternate_id": row["sample_id"],
                "shared_features": intersection,
                "shared_fraction": intersection / max(reference_l0[anchor], 1),
                "jaccard": intersection
                / max(reference_l0[anchor] + alternate_l0[i] - intersection, 1),
                "activation_cosine": float(positive),
                "token_cosine": float(token_cosine[i, anchor]),
                "negative_shared_fraction": float(
                    (shared[i, negatives] / np.maximum(reference_l0[negatives], 1)).mean()
                ),
                "negative_jaccard": float(
                    (
                        shared[i, negatives]
                        / np.maximum(
                            reference_l0[negatives] + alternate_l0[i] - shared[i, negatives], 1
                        )
                    ).mean()
                ),
                "negative_activation_cosine": float(cosine[i, negatives].mean()),
                "negative_token_cosine": float(token_cosine[i, negatives].mean()),
                "gallery_size": len(gallery),
                "retrieval_rank": 1 + wins + ties / 2,
                "top1_credit": 0 if wins else 1 / (ties + 1),
                "chance_top1": 1 / len(gallery),
            }
        )

    def summarize(group):
        delta = np.array([r["shared_fraction"] - r["negative_shared_fraction"] for r in group])
        bootstrap = np.random.default_rng(20261106).choice(delta, size=(5000, len(delta))).mean(1)
        return {
            "characters": len(group),
            **{
                key: distribution([r[key] for r in group])
                for key in (
                    "shared_features",
                    "shared_fraction",
                    "jaccard",
                    "activation_cosine",
                    "token_cosine",
                    "negative_shared_fraction",
                    "negative_jaccard",
                    "negative_activation_cosine",
                    "negative_token_cosine",
                )
            },
            "overlap_lift_ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            "top1_accuracy": float(np.mean([r["top1_credit"] for r in group])),
            "chance_top1": float(np.mean([r["chance_top1"] for r in group])),
        }

    groups = {
        "all": records,
        "seen_characters": [r for r in records if r["split"] == "train"],
        "unseen_characters": [r for r in records if r["split"] != "train"],
    }
    groups.update(
        {
            source: [r for r in records if r["source"] == source]
            for source in sorted({r["source"] for r in records})
        }
    )
    return {key: summarize(group) for key, group in groups.items() if group}, records


@torch.no_grad()
def downstream(root, model, resampler, sae, device):
    data = PaletteDataset(root, "resampler", "test")
    results = []
    for seed in (20261107, 20261108):
        generator = torch.Generator(device=device).manual_seed(seed)
        for start in range(0, len(data), 16):
            batch = data.batch(list(range(start, min(start + 16, len(data)))), device)
            x0, mask = batch["x0"].to(model.dtype), batch["latent_mask"]
            t = (
                torch.randn(len(x0), generator=generator, device=device)
                .sigmoid()
                .clamp(0.001, 0.999)
            )
            noise = torch.randn(x0.shape, generator=generator, device=device, dtype=model.dtype)
            x = ((1 - t[:, None, None]) * x0 + t[:, None, None] * noise).to(model.dtype)
            x = x.masked_fill(~mask[..., None], 0)
            text = batch["text_state"].to(model.dtype)
            original = batch["speaker"].to(model.dtype)
            compressed = resampler(original.float(), batch["speaker_mask"])
            reconstructed, _ = sae(compressed)
            cmask = torch.ones(compressed.shape[:2], device=device, dtype=torch.bool)
            states = [
                (original, batch["speaker_mask"]),
                (compressed.to(model.dtype), cmask),
                (reconstructed.to(model.dtype), cmask),
            ]
            velocities, durations = [], []
            for state, smask in states:
                velocities.append(
                    velocity(model, x, t, text, batch["text_mask"], state, smask, mask).float()
                )
                durations.append(
                    duration_log_frames(
                        model, text, batch["text_mask"], state, smask, batch["duration_features"]
                    )
                    .float()
                    .expm1()
                )
            energy = (velocities[0].square().mean(-1) * mask).sum(-1) / mask.sum(-1)
            fm_target = noise.float() - x0.float()
            fm_energy = (fm_target.square().mean(-1) * mask).sum(-1) / mask.sum(-1)
            for j in range(len(x0)):
                record = {
                    "sample_id": data.rows[start + j]["sample_id"],
                    "seed": seed,
                    "teacher_energy": energy[j].item(),
                    "fm_target_energy": fm_energy[j].item(),
                }
                for k, label in enumerate(("original", "resampler", "sae_pipeline")):
                    fm_mse = (
                        (velocities[k][j] - fm_target[j]).square().mean(-1) * mask[j]
                    ).sum() / mask[j].sum()
                    record[label + "_fm_mse"] = fm_mse.item()
                for k, label in ((1, "resampler"), (2, "sae_pipeline")):
                    mse = (
                        (velocities[k][j] - velocities[0][j]).square().mean(-1) * mask[j]
                    ).sum() / mask[j].sum()
                    record[label + "_velocity_mse"] = mse.item()
                    record[label + "_duration_relative_error"] = (
                        (durations[k][j] - durations[0][j]).abs() / durations[0][j].clamp_min(1)
                    ).item()
                results.append(record)
    return {
        "test_pairs": len(data),
        "noise_seeds": [20261107, 20261108],
        "fm_definition": "Masked per-clip MSE to noise-x0; identical cached test pairs and bf16 noise/x_t across conditions. This is distinct from teacher-velocity agreement.",
        "flow_matching": {
            label: {
                "mse": float(np.mean([r[label + "_fm_mse"] for r in results])),
                "nmse": float(
                    sum(r[label + "_fm_mse"] for r in results)
                    / sum(r["fm_target_energy"] for r in results)
                ),
            }
            for label in ("original", "resampler", "sae_pipeline")
        },
        **{
            label: {
                "velocity_mse": float(np.mean([r[label + "_velocity_mse"] for r in results])),
                "velocity_nmse": float(
                    sum(r[label + "_velocity_mse"] for r in results)
                    / sum(r["teacher_energy"] for r in results)
                ),
                "duration_relative_error": distribution(
                    [r[label + "_duration_relative_error"] for r in results]
                ),
            }
            for label in ("resampler", "sae_pipeline")
        },
    }, results


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--resampler", type=Path, help="Override the run's resampler checkpoint")
    parser.add_argument("--sae", type=Path, help="Override the run's SAE checkpoint")
    parser.add_argument("--alternate-cache", type=Path, help="Reuse existing alternate tokens")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-root")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dataset", type=Path, default=Path("data/palette/dataset"))
    parser.add_argument("--previews", type=Path, default=Path("data/palette_preview"))
    args = parser.parse_args()
    root = configure_cache(args.cache_root)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(20261106)
    report = {
        "run": str(args.run.resolve()),
        "adapter_precision": "fp32",
        "reconstruction_definition": "1 - sum((reconstruction-x)^2) / sum((x-train_mean)^2); global ratio, not waveform accuracy",
        "dead_definition": "Zero positive activations over the specified finite evaluation corpus; not proof of universal inactivity",
    }
    resampler_path = args.resampler or args.run / "resampler/last.pt"
    sae_path = args.sae or args.run / "sae/last.pt"
    report["resampler_checkpoint"] = str(resampler_path.resolve())
    report["sae_checkpoint"] = str(sae_path.resolve())
    resampler, rp = load_adapter(resampler_path, "resampler", args.device)
    resampler_hash = file_sha256(resampler_path)
    report["resampler_step"] = rp["step"]
    report["pseudo_cache_key"] = rp["data_identity"]["cache_key"]
    report["base_sha256"] = rp["base_sha256"]
    del rp
    sae, sp = load_adapter(sae_path, "sae", args.device)
    assert sp["data_identity"]["resampler_sha256"] == resampler_hash
    pointer = json.loads((args.run / "features.json").read_text())
    assert pointer["complete"] and pointer["key"] == sp["data_identity"]["cache_key"]
    assert pointer["settings"]["resampler_sha256"] == resampler_hash
    report.update(
        sae_step=sp["step"],
        feature_cache_key=pointer["key"],
        resampler_sha256=resampler_hash,
        sae_sha256=file_sha256(sae_path),
        parameters=sum(p.numel() for p in sae.parameters()),
        resampler_config=resampler.config,
        sae_config=sae.config,
        cumulative_training_unused=int((sp["feature_counts"] == 0).sum()),
        cumulative_training_activations=int(sp["feature_counts"].sum()),
    )
    if sp.get("feature_activity") is not None:
        activity = sp["feature_activity"]
        report["training_activity"] = {
            "samples_seen": activity["samples_seen"],
            "dead_after_samples": activity["dead_after_samples"],
            "recent_dead_features": int(
                (activity["samples_since_active"] >= activity["dead_after_samples"]).sum()
            ),
        }
    del sp
    gc.collect()
    rows = read_jsonl(safe_relative(root, pointer["index"]))
    assert len({r["character_group"] for r in rows}) == len(rows)
    tokens = torch.stack(
        [load_file(str(safe_relative(root, r["feature_path"])))["tokens"].float() for r in rows]
    )
    reconstructions, activations = [], []
    for start in range(0, len(tokens), 32):
        reconstruction, features = sae(tokens[start : start + 32].to(args.device))
        reconstructions.append(reconstruction.cpu())
        activations.append(features.cpu())
    x, reconstruction, features = (
        tokens.flatten(1),
        torch.cat(reconstructions).flatten(1),
        torch.cat(activations),
    )
    assert torch.isfinite(reconstruction).all() and torch.isfinite(features).all()
    train_mask = torch.tensor([r["split"] == "train" for r in rows])
    train_mean = x[train_mask].mean(0)
    report["splits"] = {}
    for split in ("train", "validation", "test", "all"):
        mask = torch.tensor([split == "all" or r["split"] == split for r in rows])
        report["splits"][split] = reconstruction_metrics(
            x[mask], reconstruction[mask], features[mask], train_mean, sae.bias.cpu()
        )
    report["by_source_test"] = {}
    for source in sorted({r["source"] for r in rows}):
        mask = torch.tensor([r["split"] == "test" and r["source"] == source for r in rows])
        report["by_source_test"][source] = reconstruction_metrics(
            x[mask], reconstruction[mask], features[mask], train_mean, sae.bias.cpu()
        )
    counts = {
        split: (
            features[torch.tensor([split == "all" or r["split"] == split for r in rows])] > 0
        ).sum(0)
        for split in ("train", "validation", "test", "all")
    }
    with (args.output / "feature_usage.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["feature", *counts])
        writer.writerows(
            [[i, *[int(counts[s][i]) for s in counts]] for i in range(features.shape[1])]
        )
    top_values, top_indices = features.topk(sae.config["k"], dim=1)
    save_file(
        {
            "indices": top_indices,
            "values": top_values,
            "tokens": tokens,
            "reconstructed": reconstruction.reshape_as(tokens),
        },
        str(args.output / "evaluation_tensors.safetensors"),
    )
    sample_metrics = [
        {
            **r,
            "mse": (reconstruction[i] - x[i]).square().mean().item(),
            "cosine": F.cosine_similarity(reconstruction[i : i + 1], x[i : i + 1]).item(),
        }
        for i, r in enumerate(rows)
    ]
    write_jsonl(args.output / "samples.jsonl", sample_metrics)
    atomic_json(args.output / "metrics.json", report)
    print("Full-corpus reconstruction and usage complete", flush=True)

    alternates = select_alternates(args.dataset, args.previews)
    write_jsonl(args.output / "alternate_manifest.jsonl", alternates)
    assets = json.loads((root / "models.json").read_text())
    assert assets["base"]["sha256"] == report["base_sha256"]
    assert json.loads((root / "pseudo.json").read_text())["key"] == report["pseudo_cache_key"]
    base, _ = load_base(assets["base"]["path"], args.device, "bf16")
    from irodori_tts.codec import DACVAECodec

    codec = None
    alt_tokens = []
    token_cache = args.output / "alternate_cache"
    token_cache.mkdir(exist_ok=True)
    for i, row in enumerate(alternates):
        assert file_sha256(Path(row["audio_path"])) == row["sha256"]
        key = fingerprint(
            [
                resampler_hash,
                assets["base"]["sha256"],
                assets["codec"]["sha256"],
                row["sha256"],
                "fp32-adapter-bf16-base-normalize16",
            ]
        )
        path = token_cache / f"{key}.safetensors"
        if args.alternate_cache and (args.alternate_cache / path.name).exists():
            path = args.alternate_cache / path.name
        if path.exists():
            alt_tokens.append(load_file(str(path))["tokens"])
        else:
            if codec is None:
                codec = DACVAECodec.load(
                    assets["codec"]["path"], device=args.device, dtype=torch.float32
                )
            audio_path = Path(row["audio_path"])
            wave, sr = decode_audio(audio_path.read_bytes(), audio_path.suffix)
            latent = codec.encode_waveform(torch.from_numpy(wave.T.copy()), sr)
            state = encode_reference(base, latent)
            mask = torch.ones(state.shape[:2], device=args.device, dtype=torch.bool)
            alt_tokens.append(resampler(state.float(), mask).cpu())
            save_file({"tokens": alt_tokens[-1]}, str(path))
        if (i + 1) % 40 == 0:
            print(f"Alternate clips {i + 1}/{len(alternates)}", flush=True)
    del codec
    gc.collect()
    alt_tokens = torch.cat(alt_tokens)
    alt_features = torch.cat(
        [sae.encode(chunk.to(args.device)).cpu() for chunk in alt_tokens.split(32)]
    )
    alt_reconstruction = torch.cat(
        [sae.decode(chunk.to(args.device)).cpu() for chunk in alt_features.split(32)]
    ).flatten(1)
    report["alternate_reconstruction"] = {}
    for label, train_character in (("seen_characters", True), ("unseen_characters", False)):
        mask = torch.tensor([(r["anchor_split"] == "train") == train_character for r in alternates])
        report["alternate_reconstruction"][label] = reconstruction_metrics(
            alt_tokens.flatten(1)[mask],
            alt_reconstruction[mask],
            alt_features[mask],
            train_mean,
            sae.bias.cpu(),
        )
    report["unused_including_alternates"] = int(
        ((features > 0).any(0) | (alt_features > 0).any(0)).logical_not().sum()
    )
    report["same_character"], pairs = compare_characters(
        rows, features, x, alternates, alt_features, alt_tokens.flatten(1), args.device
    )
    report["same_character"]["method"] = {
        "selection": "One pre-existing preview per character, different source utterance and transcript; sorted sample IDs, no activation-based selection",
        "negative_control": "All other reference characters in the same source and original split; each query has equal summary weight",
        "heldout_counts": dict(Counter(r["anchor_split"] for r in alternates)),
        "limits": "Convenience preview subset; 1 pair per character. Consistency is not proof of disentangled voice/style factors.",
    }
    write_jsonl(args.output / "character_pairs.jsonl", pairs)
    vals, ids = alt_features.topk(sae.config["k"], dim=1)
    save_file(
        {"indices": ids, "values": vals, "tokens": alt_tokens},
        str(args.output / "alternate_tensors.safetensors"),
    )
    atomic_json(args.output / "metrics.json", report)
    print("Same-character comparison complete", flush=True)
    report["downstream"], predictions = downstream(root, base, resampler, sae, args.device)
    write_jsonl(args.output / "downstream.jsonl", predictions)
    atomic_json(args.output / "metrics.json", report)
    print(json.dumps({"output": str(args.output), "status": "complete"}), flush=True)


if __name__ == "__main__":
    main()
