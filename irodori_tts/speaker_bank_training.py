"""Direct, character-balanced speaker inversion on cached real audio/text pairs."""

from __future__ import annotations

import hashlib
import io
import json
import random
from collections import OrderedDict
from pathlib import Path

import torch
from safetensors.torch import load as load_safetensors
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .codec import patchify_latent
from .palette_io import file_sha256, read_jsonl


class SpeakerBank(nn.Module):
    """Separate parameters give Adam a separate clock and no inactive-row momentum.

    All characters start from the SAME randomly initialized, distinct token slots.
    Only selected parameters enter the graph; stacking the entire bank first would
    give inactive parameters zero gradients and incorrectly advance Adam for them.
    """

    def __init__(self, count, tokens=8, dim=768, init_std=0.02, seed=20261106):
        super().__init__()
        if min(count, tokens, dim) < 1 or init_std < 0:
            raise ValueError("Invalid speaker bank dimensions or initialization")
        initial = torch.randn(tokens, dim, generator=torch.Generator().manual_seed(seed))
        self.register_buffer("initial", initial * init_std)
        self.embeddings = nn.ParameterList(
            [nn.Parameter(self.initial.clone()) for _ in range(count)]
        )

    def forward(self, indices, *, dtype):
        return torch.stack([self.embeddings[i] for i in indices]).to(dtype=dtype)

    @torch.no_grad()
    def snapshot(self):
        return torch.stack(list(self.embeddings)).detach().cpu().float()


class CharacterSampler:
    """One update per character per shuffled round; resumable utterance queues."""

    def __init__(self, training_indices, seed):
        if not training_indices or any(not rows for rows in training_indices):
            raise ValueError("Every character must have training utterances")
        self.training_indices = training_indices
        self.rng = random.Random(seed)
        self.updates = [0] * len(training_indices)
        self.character_order = []
        self.utterance_orders = [[] for _ in training_indices]

    def next(self, characters, utterances, target_updates):
        if not self.character_order:
            self.character_order = [i for i, n in enumerate(self.updates) if n < target_updates]
            self.rng.shuffle(self.character_order)
        chosen = self.character_order[:characters]
        del self.character_order[:characters]
        indices, speakers = [], []
        for character in chosen:
            queue = self.utterance_orders[character]
            while len(queue) < utterances:
                order = list(self.training_indices[character])
                self.rng.shuffle(order)
                queue.extend(order)
            indices.extend(queue[:utterances])
            del queue[:utterances]
            speakers.extend([character] * utterances)
        return chosen, indices, speakers

    def state_dict(self):
        return {
            "random_state": self.rng.getstate(),
            "updates": list(self.updates),
            "character_order": list(self.character_order),
            "utterance_orders": [list(v) for v in self.utterance_orders],
        }

    def load_state_dict(self, state):
        if len(state["updates"]) != len(self.training_indices):
            raise ValueError("Sampler character count changed")
        self.rng.setstate(state["random_state"])
        self.updates = list(state["updates"])
        self.character_order = list(state["character_order"])
        self.utterance_orders = [list(v) for v in state["utterance_orders"]]


class SpeakerDataset:
    """Immutable SSD caches, bounded host RAM, and preserved absent-caption masks."""

    def __init__(self, root, characters=None, cache_mib=512):
        self.root = Path(root).resolve()
        self.pointer = json.loads((self.root / "cache.json").read_text())
        verification = json.loads((self.root / "verification.json").read_text())
        manifest = self.root / "training_manifest.jsonl"
        if not self.pointer["complete"] or not verification["verified"]:
            raise ValueError("Complete and verify the dataset before training")
        if file_sha256(manifest) != self.pointer["training_manifest_sha256"]:
            raise ValueError("Training manifest hash mismatch")
        rows = read_jsonl(manifest)
        names = sorted({r["character_group"] for r in rows})
        if characters:
            unknown = set(characters) - set(names)
            if unknown:
                raise ValueError(f"Unknown characters: {sorted(unknown)}")
            names = sorted(set(characters))
        self.names = names
        self.name_to_index = {name: i for i, name in enumerate(names)}
        self.rows = [r for r in rows if r["character_group"] in self.name_to_index]
        if len({r["sample_id"] for r in self.rows}) != len(self.rows):
            raise ValueError("Duplicate sample IDs")
        self.splits = {s: [[] for _ in names] for s in ("train", "validation", "test")}
        for i, row in enumerate(self.rows):
            if row["speaker_id"] != row["character_group"]:
                raise ValueError("Speaker identity mismatch")
            self.splits[row["utterance_split"]][self.name_to_index[row["character_group"]]].append(
                i
            )
        self.characters = []
        for i, name in enumerate(names):
            if any(not split[i] for split in self.splits.values()):
                raise ValueError(f"Missing utterance split: {name}")
            values = [self.rows[j] for split in self.splits.values() for j in split[i]]
            if len({r["text"] for r in values}) != len(values):
                raise ValueError(f"Text overlap between utterance splits: {name}")
            if len({r["sae_split"] for r in values}) != 1:
                raise ValueError(f"SAE character split mismatch: {name}")
            self.characters.append(
                {
                    "index": i,
                    "character_group": name,
                    "source": values[0]["source"],
                    "sae_split": values[0]["sae_split"],
                    "utterance_counts": {s: len(v[i]) for s, v in self.splits.items()},
                }
            )
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.cache_limit = int(cache_mib * 1024**2)
        self.verified = set()

    def tensors(self, index, patch_size):
        key = (index, patch_size)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        row = self.rows[index]
        raw_latent = Path(row["latent_path"]).read_bytes()
        raw_conditions = Path(row["condition_path"]).read_bytes()
        if index not in self.verified:
            for raw, expected in (
                (raw_latent, row["latent_sha256"]),
                (raw_conditions, row["condition_sha256"]),
            ):
                if hashlib.sha256(raw).hexdigest() != expected:
                    raise ValueError(f"Cache hash mismatch: {row['sample_id']}")
        latent = torch.load(io.BytesIO(raw_latent), map_location="cpu", weights_only=True)
        tensors = load_safetensors(raw_conditions)
        if latent.shape != (row["num_frames"], 32):
            raise ValueError(f"Invalid latent shape: {row['sample_id']}")
        tensors["x0"] = patchify_latent(latent[None], patch_size)[0].float()
        if not len(tensors["x0"]) or not all(torch.isfinite(v).all() for v in tensors.values()):
            raise ValueError(f"Invalid cached tensors: {row['sample_id']}")
        if bool(tensors["caption_mask"].any()) != bool(row["caption"]):
            raise ValueError(f"Caption mask mismatch: {row['sample_id']}")
        if bool(tensors["has_caption"]) != bool(row["caption"]):
            raise ValueError(f"Caption flag mismatch: {row['sample_id']}")
        self.verified.add(index)
        size = sum(v.numel() * v.element_size() for v in tensors.values())
        if size <= self.cache_limit:
            while self.cache and self.cache_bytes + size > self.cache_limit:
                _, old = self.cache.popitem(last=False)
                self.cache_bytes -= sum(v.numel() * v.element_size() for v in old.values())
            self.cache[key] = tensors
            self.cache_bytes += size
        return tensors

    def batch(self, indices, base):
        values = [self.tensors(i, base.cfg.latent_patch_size) for i in indices]
        return collate_conditions(values, base.device, base.dtype)


def collate_conditions(values, device, dtype):
    result = {}
    for name in ("x0", "text", "caption"):
        result[name] = pad_sequence([v[name] for v in values], batch_first=True).to(device)
        masks = [
            torch.ones(len(v[name]), dtype=torch.bool) if name == "x0" else v[name + "_mask"].bool()
            for v in values
        ]
        result[name + "_mask"] = pad_sequence(masks, batch_first=True).to(device)
        if name != "x0":
            result[name] = result[name].to(dtype)
    for name in ("duration_features", "log_frames", "has_caption"):
        result[name] = torch.stack([v[name] for v in values]).to(device)
    return result


def noisy_speaker_latents(batch, noise, t, dtype):
    x0 = batch["x0"].float()
    xt = ((1 - t[:, None, None]) * x0 + t[:, None, None] * noise).to(dtype)
    return xt.masked_fill(~batch["x0_mask"][..., None], 0)


def predict_speaker_velocity(base, batch, speaker, xt, t):
    speaker_mask = torch.ones(speaker.shape[:2], device=base.device, dtype=torch.bool)
    return base.forward_with_encoded_conditions(
        xt,
        t,
        batch["text"],
        batch["text_mask"],
        speaker,
        speaker_mask,
        batch["caption"],
        batch["caption_mask"],
        latent_mask=batch["x0_mask"],
    )


def utterance_mse(prediction, target, mask):
    error = (prediction.float() - target.float()).square().mean(-1)
    return (error * mask).sum(-1) / mask.sum(-1).clamp_min(1)


def speaker_losses(base, batch, speaker, cfg, *, generator=None, noise=None, t=None):
    """Per-utterance losses; each utterance has equal weight irrespective of length."""
    x0 = batch["x0"].float()
    if noise is None:
        noise = torch.randn(x0.shape, device=base.device, generator=generator)
    if t is None:
        t = (
            torch.randn(len(x0), device=base.device, generator=generator)
            .sigmoid()
            .clamp(0.001, 0.999)
        )
    xt = noisy_speaker_latents(batch, noise, t, base.dtype)
    predicted = predict_speaker_velocity(base, batch, speaker, xt, t)
    fm = utterance_mse(predicted, noise - x0, batch["x0_mask"])
    speaker_mask = torch.ones(speaker.shape[:2], device=base.device, dtype=torch.bool)
    frames = base.predict_duration_log_frames(
        text_state=batch["text"],
        text_mask=batch["text_mask"],
        speaker_state=speaker,
        speaker_mask=speaker_mask,
        caption_state=batch["caption"],
        caption_mask=batch["caption_mask"],
        duration_features=batch["duration_features"],
        has_speaker=torch.ones(len(x0), device=base.device, dtype=torch.bool),
        has_caption=batch["has_caption"].bool(),
        detach_condition=False,
    ).float()
    duration = F.huber_loss(
        frames, batch["log_frames"], delta=cfg["duration_huber_delta"], reduction="none"
    )
    return {
        "loss": fm + cfg["duration_weight"] * duration,
        "fm_mse": fm,
        "duration_huber": duration,
        "duration_frames_mae": (frames.expm1() - batch["log_frames"].expm1()).abs(),
    }


def fixed_evaluation_noise(dataset, indices, batch, seed, timestep_index):
    # Sample-specific seeds and unpadded draws make validation independent of
    # batch size, character order, training RNG, and interruption/resumption.
    noise = torch.zeros_like(batch["x0"])
    for i, index in enumerate(indices):
        key = f"{seed}:{dataset.rows[index]['sample_id']}:{timestep_index}"
        local_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") % (
            2**63 - 1
        )
        generator = torch.Generator(device=noise.device).manual_seed(local_seed)
        length = int(batch["x0_mask"][i].sum())
        noise[i, :length] = torch.randn(
            (length, noise.shape[-1]), device=noise.device, generator=generator
        )
    return noise


@torch.no_grad()
def evaluate_character(base, dataset, character, embedding, cfg, split="validation"):
    indices = dataset.splits[split][character]
    totals, count = {}, 0
    for offset in range(0, len(indices), cfg["eval_batch_size"]):
        selected = indices[offset : offset + cfg["eval_batch_size"]]
        batch = dataset.batch(selected, base)
        speaker = embedding.to(device=base.device, dtype=base.dtype)[None].expand(
            len(selected), -1, -1
        )
        for j, timestep in enumerate(cfg["eval_timesteps"]):
            noise = fixed_evaluation_noise(dataset, selected, batch, cfg["seed"] + 91, j)
            metrics = speaker_losses(
                base,
                batch,
                speaker,
                cfg,
                noise=noise,
                t=torch.full((len(selected),), timestep, device=base.device),
            )
            for key, value in metrics.items():
                if not torch.isfinite(value).all():
                    raise ValueError(f"Non-finite evaluation metric: {key}")
                totals[key] = totals.get(key, 0.0) + float(value.sum())
            count += len(selected)
    return {key: value / count for key, value in totals.items()}


def atomic_torch_save(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
