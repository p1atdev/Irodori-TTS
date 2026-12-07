"""Losses, SSD tensor loading, reproducible sampling and ScheduleFree checkpoints."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from .palette_io import read_jsonl, safe_relative
from .palette_runtime import duration_log_frames, velocity


def padded(values):
    lengths = torch.tensor([v.shape[0] for v in values])
    state = torch.nn.utils.rnn.pad_sequence(values, batch_first=True)
    return state, torch.arange(state.shape[1])[None] < lengths[:, None]


class PaletteDataset:
    def __init__(
        self,
        root: Path,
        stage: str,
        split: str,
        *,
        allow_partial=False,
        duration=False,
        fm=False,
        feature_pointer: Path | None = None,
    ):
        self.root, self.stage = root, stage
        self.fm = fm
        self._tensor_cache = OrderedDict()
        pointer_path = (
            root / "pseudo.json"
            if stage == "resampler"
            else (feature_pointer or root / "features.json")
        )
        pointer = json.loads(pointer_path.read_text())
        if not pointer["complete"] and not allow_partial:
            raise ValueError(
                "Cache is incomplete. Finish preparation, or use --allow-partial for a smoke test."
            )
        self.pointer = pointer
        self.rows = [
            r for r in read_jsonl(safe_relative(root, pointer["index"])) if r["split"] == split
        ]
        self.pseudo_by_reference = {}
        self.duration_pseudo_key = None
        if stage == "sae" and (duration or fm):
            pseudo = json.loads((root / "pseudo.json").read_text())
            if not pseudo["complete"] and not allow_partial:
                raise ValueError("SAE conditioning requires a complete pseudo cache")
            self.duration_pseudo_key = pseudo["key"]
            if pseudo["settings"]["references"] != pointer["settings"]["reference_key"]:
                raise ValueError("Feature cache and pseudo cache refer to different references")
            for row in read_jsonl(safe_relative(root, pseudo["index"])):
                if row["split"] == split:
                    self.pseudo_by_reference.setdefault(row["reference_id"], row)
            if any(r["sample_id"] not in self.pseudo_by_reference for r in self.rows):
                raise ValueError(
                    "SAE duration/FM loss requires one cached text condition per reference"
                )
        if not self.rows:
            raise ValueError(f"No {split} records for {stage}")

    def __len__(self):
        return len(self.rows)

    def tensors(self, relative):
        if relative not in self._tensor_cache:
            self._tensor_cache[relative] = load_file(str(safe_relative(self.root, relative)))
            if len(self._tensor_cache) > 128:
                self._tensor_cache.popitem(last=False)
        self._tensor_cache.move_to_end(relative)
        return self._tensor_cache[relative]

    def batch(self, indices, device):
        rows = [self.rows[i] for i in indices]
        data = {}
        if self.stage == "resampler":
            samples = [self.tensors(r["pseudo_path"]) for r in rows]
            references = [self.tensors(r["reference_path"]) for r in rows]
            data["x0"], data["latent_mask"] = padded([s["x0"] for s in samples])
            data["speaker"], data["speaker_mask"] = padded([s["speaker_state"] for s in references])
            data["text_state"], data["text_mask"] = padded([s["text_state"] for s in samples])
            data["duration_features"] = torch.stack([s["duration_features"] for s in samples])
        else:
            data["tokens"] = torch.stack([self.tensors(r["feature_path"])["tokens"] for r in rows])
            if self.pseudo_by_reference:
                samples = [
                    self.tensors(self.pseudo_by_reference[r["sample_id"]]["pseudo_path"])
                    for r in rows
                ]
                data["text_state"], data["text_mask"] = padded([s["text_state"] for s in samples])
                data["duration_features"] = torch.stack([s["duration_features"] for s in samples])
                if self.fm:
                    data["x0"], data["latent_mask"] = padded([s["x0"] for s in samples])
        return {k: v.to(device) for k, v in data.items()}


class BatchOrder:
    """Checkpointable shuffled epochs, independent of diffusion/evaluation RNG."""

    def __init__(self, count: int, seed: int):
        self.count = count
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(count, generator=self.generator)
        self.cursor = 0

    def next(self, size):
        result = []
        while len(result) < size:
            if self.cursor == self.count:
                self.order = torch.randperm(self.count, generator=self.generator)
                self.cursor = 0
            end = min(self.count, self.cursor + size - len(result))
            result.extend(self.order[self.cursor : end].tolist())
            self.cursor = end
        return result

    def state_dict(self):
        return {
            "generator": self.generator.get_state(),
            "order": self.order,
            "cursor": self.cursor,
            "count": self.count,
        }

    def load_state_dict(self, value):
        if self.count != value["count"]:
            raise ValueError("Dataset size changed since checkpoint")
        self.generator.set_state(value["generator"])
        self.order, self.cursor = value["order"], value["cursor"]


class FeatureActivity:
    """Recent main-TopK activity, counted in reference examples at batch boundaries.

    Repeated examples count again. AuxK and validation activations never reset
    these ages. Keep this training state outside the inference model state_dict.
    """

    def __init__(self, features: int, dead_after_samples: int):
        if features < 1 or dead_after_samples < 1:
            raise ValueError("Feature count and inactivity window must be positive")
        self.dead_after_samples = dead_after_samples
        self.samples_since_active = torch.zeros(features, dtype=torch.long)
        self.samples_seen = 0

    @property
    def dead_mask(self):
        return self.samples_since_active >= self.dead_after_samples

    def update(self, counts, batch_size: int):
        if batch_size < 1 or counts.shape != self.samples_since_active.shape:
            raise ValueError("Invalid activity batch size or feature counts")
        self.samples_since_active += batch_size
        self.samples_since_active[counts.detach().cpu() > 0] = 0
        self.samples_seen += batch_size

    def state_dict(self):
        return {
            "dead_after_samples": self.dead_after_samples,
            "samples_since_active": self.samples_since_active.clone(),
            "samples_seen": self.samples_seen,
        }

    def load_state_dict(self, state):
        ages = state["samples_since_active"]
        if (
            state["dead_after_samples"] != self.dead_after_samples
            or ages.shape != self.samples_since_active.shape
            or ages.dtype != torch.long
            or (ages < 0).any()
            or state["samples_seen"] < 0
            or (ages > state["samples_seen"]).any()
        ):
            raise ValueError("Incompatible feature activity state")
        self.samples_since_active.copy_(ages.cpu())
        self.samples_seen = state["samples_seen"]


def auxk_residual_loss(adapter, scores, reconstruction, tokens, dead_mask, k):
    """Fit detached residuals using inactive features, without a decoder bias.

    The main and auxiliary losses both use MSE in the original token units.
    A feature with a nonpositive ReLU score cannot receive an AuxK gradient.
    """
    if k < 1:
        raise ValueError("AuxK k must be positive")
    count = int(dead_mask.sum())
    if count == 0:
        return reconstruction.new_zeros(()), reconstruction.new_zeros(())
    values, indices = scores.masked_fill(~dead_mask, -torch.inf).topk(min(k, count), dim=-1)
    auxiliary = torch.zeros_like(scores).scatter(-1, indices, values)
    prediction = auxiliary @ F.normalize(adapter.dictionary, dim=1)
    residual = (tokens.flatten(1).float() - reconstruction.flatten(1).float()).detach()
    loss = F.mse_loss(prediction.float(), residual)
    return loss, (values > 0).sum(dim=-1).float().mean().detach()


def masked_mse(prediction, target, mask):
    error = (prediction.float() - target.float()).square().mean(dim=-1)
    return ((error * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).mean()


def resampler_loss(adapter, base, batch, config, *, generator=None):
    dtype = base.dtype
    state, mask = batch["speaker"], batch["speaker_mask"]
    x0 = batch["x0"].to(dtype)
    t = torch.sigmoid(torch.randn(x0.shape[0], device=x0.device, generator=generator)).clamp(
        0.001, 0.999
    )
    noise = torch.randn(x0.shape, device=x0.device, dtype=dtype, generator=generator)
    x = (1 - t[:, None, None]) * x0 + t[:, None, None] * noise
    x = x.to(dtype).masked_fill(~batch["latent_mask"][..., None], 0)
    text = batch["text_state"].to(dtype)
    with torch.no_grad():
        target = velocity(
            base, x, t, text, batch["text_mask"], state.to(dtype), mask, batch["latent_mask"]
        )
        target_duration = duration_log_frames(
            base, text, batch["text_mask"], state.to(dtype), mask, batch["duration_features"]
        )
    compressed = adapter(state.float(), mask)
    compressed_mask = torch.ones(compressed.shape[:2], device=x.device, dtype=torch.bool)
    # Do NOT put the frozen student's forward in no_grad: gradients to the
    # resampler flow through these shared frozen DiT weights.
    prediction = velocity(
        base,
        x,
        t,
        text,
        batch["text_mask"],
        compressed.to(dtype),
        compressed_mask,
        batch["latent_mask"],
    )
    duration = duration_log_frames(
        base,
        text,
        batch["text_mask"],
        compressed.to(dtype),
        compressed_mask,
        batch["duration_features"],
    )
    v_loss = masked_mse(prediction, target, batch["latent_mask"])
    d_loss = F.mse_loss(duration.float(), target_duration.float())
    mean_loss = F.mse_loss(compressed[:, 0].float(), state[:, 0].float())
    loss = v_loss + config["duration_weight"] * d_loss + config["summary_weight"] * mean_loss
    energy = masked_mse(target, torch.zeros_like(target), batch["latent_mask"]).clamp_min(1e-8)
    return (
        loss,
        {
            "loss": loss.detach(),
            "velocity_mse": v_loss.detach(),
            "velocity_nmse": (v_loss / energy).detach(),
            "duration_mse": d_loss.detach(),
            "summary_mse": mean_loss.detach(),
        },
        None,
    )


def sae_flow_matching_loss(base, reconstruction, batch, *, generator=None):
    """Conditional FM on pseudo x0; gradients pass through the frozen DiT.

    x_t = (1-t)*x0 + t*noise, so the target velocity is noise-x0.
    This is not the teacher-velocity consistency objective used by Resampler.
    """
    x0 = batch["x0"].float()
    t = (
        torch.randn(x0.shape[0], device=x0.device, generator=generator)
        .sigmoid()
        .clamp(0.001, 0.999)
    )
    noise = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator)
    x = ((1 - t[:, None, None]) * x0 + t[:, None, None] * noise).to(base.dtype)
    x = x.masked_fill(~batch["latent_mask"][..., None], 0)
    mask = torch.ones(reconstruction.shape[:2], device=x.device, dtype=torch.bool)
    prediction = velocity(
        base,
        x,
        t,
        batch["text_state"].to(base.dtype),
        batch["text_mask"],
        reconstruction.to(base.dtype),
        mask,
        batch["latent_mask"],
    )
    target = (noise - x0).detach()
    loss = masked_mse(prediction, target, batch["latent_mask"])
    energy = masked_mse(target, torch.zeros_like(target), batch["latent_mask"]).clamp_min(1e-8)
    return loss, loss / energy


def sae_loss(adapter, duration_model, batch, config, *, activity=None, generator=None):
    tokens = batch["tokens"].float()
    features, scores = adapter.encode_with_scores(tokens)
    reconstruction = adapter.decode(features)
    counts = (features.detach() > 0).sum(dim=0)
    recon = F.mse_loss(reconstruction.float(), tokens)
    summary = F.mse_loss(reconstruction[:, 0].float(), tokens[:, 0])
    d_loss = recon.new_zeros(())
    if config["duration_weight"]:
        dtype = next(duration_model.parameters()).dtype
        mask = torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
        text = batch["text_state"].to(dtype)
        with torch.no_grad():
            target = duration_log_frames(
                duration_model,
                text,
                batch["text_mask"],
                tokens.to(dtype),
                mask,
                batch["duration_features"],
            )
        predicted = duration_log_frames(
            duration_model,
            text,
            batch["text_mask"],
            reconstruction.to(dtype),
            mask,
            batch["duration_features"],
        )
        d_loss = F.mse_loss(predicted.float(), target.float())
    fm_loss, fm_nmse = recon.new_zeros(()), recon.new_zeros(())
    fm_weight = config.get("fm_weight", 0.0)
    if fm_weight:
        fm_loss, fm_nmse = sae_flow_matching_loss(
            duration_model, reconstruction, batch, generator=generator
        )
    base_loss = (
        recon
        + config["summary_weight"] * summary
        + config["duration_weight"] * d_loss
        + fm_weight * fm_loss
    )
    aux_loss, aux_l0 = recon.new_zeros(()), recon.new_zeros(())
    eligible = recon.new_zeros(())
    aux_weight = config.get("auxk_weight", 0.0)
    # Validation omits AuxK and never changes the training activity window.
    # Current main activations are ineligible for AuxK.
    if aux_weight and adapter.training and torch.is_grad_enabled():
        if activity is None:
            raise ValueError("AuxK training requires feature activity state")
        dead_mask = activity.dead_mask.to(tokens.device) & (counts == 0)
        eligible = dead_mask.sum()
        aux_loss, aux_l0 = auxk_residual_loss(
            adapter, scores, reconstruction, tokens, dead_mask, config["auxk_k"]
        )
    loss = base_loss + aux_weight * aux_loss
    energy = (tokens.flatten(1) - adapter.bias.detach()).square().mean().clamp_min(1e-8)
    return (
        loss,
        {
            "loss": loss.detach(),
            "base_loss": base_loss.detach(),
            "fm_mse": fm_loss.detach(),
            "fm_nmse": fm_nmse.detach(),
            "fm_weighted_loss": (fm_weight * fm_loss).detach(),
            "auxk_mse": aux_loss.detach(),
            "auxk_weighted_loss": (aux_weight * aux_loss).detach(),
            "auxk_l0": aux_l0,
            "auxk_eligible_features": eligible.detach(),
            "reconstruction_mse": recon.detach(),
            "centered_nmse": (recon / energy).detach(),
            "summary_mse": summary.detach(),
            "duration_mse": d_loss.detach(),
            "l0": (features > 0).sum(dim=-1).float().mean().detach(),
        },
        counts,
    )


def save_checkpoint(
    path,
    adapter,
    optimizer,
    *,
    stage,
    step,
    order,
    data_identity,
    base_sha256,
    train_config,
    feature_counts=None,
    feature_activity=None,
    best_validation=None,
):
    """Save x (eval iterate), its matching optimizer state, and resume RNG state."""
    was_training = adapter.training
    optimizer.eval()
    adapter.eval()
    try:
        payload = {
            "format_version": 1,
            "stage": stage,
            "weight_mode": "eval",
            "step": step,
            "model_config": adapter.config,
            "train_config": train_config,
            "model": adapter.state_dict(),
            "optimizer": optimizer.state_dict(),
            "order": order.state_dict(),
            "data_identity": data_identity,
            "base_sha256": base_sha256,
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "feature_counts": feature_counts,
            "feature_activity": (
                feature_activity.state_dict() if feature_activity is not None else None
            ),
            "best_validation": best_validation,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        if was_training:
            optimizer.train()
            adapter.train()
