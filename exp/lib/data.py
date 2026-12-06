"""Stratified character cohort selection and cached dataset loading for ./exp/."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

import torch

from irodori_tts.speaker_bank_training import (
    CharacterSampler,
    SpeakerDataset,
    evaluate_character,
    fixed_evaluation_noise,
    speaker_losses,
)

from .io import DEFAULT_DATASET_ROOT, read_jsonl

SOURCES = ("arknights", "eroge_v2", "fgo", "genshin")


def select_stratified_characters(
    *,
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    sae_split: str,
    per_source: int,
    salt: str = "exp_v1",
) -> list[str]:
    """Deterministically select `per_source` characters per source from a given `sae_split`."""
    rows = read_jsonl(dataset_root / "characters.jsonl")
    by_source: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        if row["sae_split"] == sae_split:
            by_source[row["source"]].append(row["character_group"])

    selected: list[str] = []
    for source in SOURCES:
        pool = sorted(
            by_source[source],
            key=lambda name: hashlib.sha256(f"{salt}|{sae_split}|{name}".encode()).digest(),
        )
        if len(pool) < per_source:
            raise ValueError(f"Only {len(pool)} characters in {source}/{sae_split}, need {per_source}")
        selected.extend(pool[:per_source])
    return sorted(selected)


def load_frozen_teacher(dataset: SpeakerDataset, *, precision: str = "bf16", device: str = "cuda"):
    """Load frozen Irodori-TTS-v4.1-Small matching the cached dataset hash."""
    from irodori_tts.palette_runtime import load_base
    from .io import file_sha256

    base_asset = dataset.pointer["identity"]["assets"]["base"]
    model_path = Path(base_asset["path"])
    if file_sha256(model_path) != base_asset["sha256"]:
        raise ValueError("Frozen teacher checkpoint hash mismatch")
    model, tokenizer = load_base(model_path, device=device, precision=precision)
    model.gradient_checkpointing = False
    model.requires_grad_(False).eval()
    return model, tokenizer


def load_frozen_codec(dataset: SpeakerDataset, *, device: str = "cuda"):
    """Load frozen Semantic-DACVAE matching the cached dataset hash."""
    from irodori_tts.codec import DACVAECodec
    from .io import file_sha256

    codec_asset = dataset.pointer["identity"]["assets"]["codec"]
    codec_path = Path(codec_asset["path"])
    if file_sha256(codec_path) != codec_asset["sha256"]:
        raise ValueError("Frozen codec checkpoint hash mismatch")
    return DACVAECodec.load(codec_path, device=device, dtype=torch.float32)


def strip_batch_caption(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Zero out caption conditioning masks so training/eval matches caption-free synthesis."""
    out = dict(batch)
    out["caption_mask"] = torch.zeros_like(batch["caption_mask"])
    out["has_caption"] = torch.zeros_like(batch["has_caption"])
    return out


@torch.no_grad()
def evaluate_bank(
    teacher,
    dataset: SpeakerDataset,
    embeddings: torch.Tensor,
    *,
    split: str = "validation",
    eval_batch_size: int = 8,
    eval_timesteps: tuple[float, ...] = (0.15, 0.35, 0.65, 0.85),
    duration_weight: float = 0.1,
    duration_huber_delta: float = 0.1,
    seed: int = 20261206,
    strip_caption: bool = False,
    char_indices: list[int] | None = None,
) -> dict[str, float]:
    """Compute character-macro FM / duration losses on `validation` or `test` utterances."""
    cfg = {
        "eval_batch_size": eval_batch_size,
        "eval_timesteps": list(eval_timesteps),
        "duration_weight": duration_weight,
        "duration_huber_delta": duration_huber_delta,
        "seed": seed,
    }
    target_chars = range(len(dataset.names)) if char_indices is None else char_indices
    rows = []
    if not strip_caption:
        rows = [
            evaluate_character(teacher, dataset, i, embeddings[i], cfg, split=split)
            for i in target_chars
        ]
    else:
        for i in target_chars:
            indices = dataset.splits[split][i]
            totals, count = {}, 0
            for offset in range(0, len(indices), eval_batch_size):
                selected = indices[offset : offset + eval_batch_size]
                batch = strip_batch_caption(dataset.batch(selected, teacher))
                speaker = embeddings[i].to(device=teacher.device, dtype=teacher.dtype)[None].expand(
                    len(selected), -1, -1
                )
                for j, timestep in enumerate(eval_timesteps):
                    noise = fixed_evaluation_noise(dataset, selected, batch, seed + 91, j)
                    metrics = speaker_losses(
                        teacher,
                        batch,
                        speaker,
                        cfg,
                        noise=noise,
                        t=torch.full((len(selected),), timestep, device=teacher.device),
                    )
                    for key, value in metrics.items():
                        totals[key] = totals.get(key, 0.0) + float(value.sum())
                    count += len(selected)
            rows.append({key: value / count for key, value in totals.items()})
    keys = ("loss", "fm_mse", "duration_huber", "duration_frames_mae")
    return {k: float(sum(r[k] for r in rows) / len(rows)) for k in keys}


__all__ = [
    "SOURCES",
    "CharacterSampler",
    "SpeakerDataset",
    "evaluate_bank",
    "load_frozen_codec",
    "load_frozen_teacher",
    "select_stratified_characters",
    "speaker_losses",
    "strip_batch_caption",
]
