#!/usr/bin/env python3
"""Stage 1 (exp/003): Refiner-PCA64 warm-started & tempered-F0 CanonicalSpeakerBottleneck."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset, Sampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from irodori_tts.config import ModelConfig, merge_dataclass_overrides
from irodori_tts.inference_runtime import _load_checkpoint_for_inference, _move_inference_module
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.rf import rf_interpolate, rf_velocity_target, sample_stratified_logit_normal_t

from exp.lib.eval_sref import F0_BANDS
from exp.lib.paths import BASE_MODEL_PATH, CACHED_TRAINING_MANIFEST_PATH, OUTPUTS_ROOT
from exp.lib.tts import encode_reference_latents
from model_sref import BottleneckConfig, CanonicalSpeakerBottleneck, compute_pca64_warmstart

OUT_DIR = OUTPUTS_ROOT / "003_refined_bottleneck_and_knn_mixup_flow"
STAGE1_DIR = OUT_DIR / "stage1"
DEFAULT_F0_JSON = OUTPUTS_ROOT / "002_aligned_bottleneck_and_flow_prior" / "train_char_f0.json"
DEFAULT_ANCHOR_NPZ = (
    OUTPUTS_ROOT / "001_sref_eval_and_linear_baseline" / "spaces" / "L3_k32_d64.npz"
)
DEFAULT_REFINER_MEAN_NPY = OUT_DIR / "train_refiner_mean768.npy"


def load_frozen_base_model(
    checkpoint_path: Path = BASE_MODEL_PATH,
    *,
    device: torch.device,
    gradient_checkpointing: bool = False,
) -> TextToLatentRFDiT:
    """Load Irodori-TTS-v4.1-Small in bf16 with all weights frozen."""
    model_state, model_cfg_dict, _, text_encoder_config = _load_checkpoint_for_inference(
        checkpoint_path
    )
    model_cfg = merge_dataclass_overrides(
        ModelConfig(),
        model_cfg_dict,
        section="checkpoint model_config",
    )
    model = TextToLatentRFDiT(
        model_cfg,
        pretrained_backbone_config=text_encoder_config,
        load_pretrained_backbone_weights=not model_cfg.use_pretrained_text_encoder,
    )
    model.load_state_dict(
        model_state,
        assign=bool(model_cfg.use_pretrained_text_encoder),
    )
    model = _move_inference_module(model, device=device, dtype=torch.bfloat16)
    model.requires_grad_(False)
    model.train()
    for subname in (
        "pretrained_text_backbone",
        "text_encoder",
        "text_norm",
        "speaker_encoder",
        "speaker_norm",
        "caption_encoder",
        "caption_norm",
        "duration_predictor",
    ):
        sub = getattr(model, subname, None)
        if sub is not None:
            sub.eval()
    model.gradient_checkpointing = bool(gradient_checkpointing)
    return model


def _load_concat_latent(latent_paths: list[str], *, min_frames: int, max_frames: int) -> torch.Tensor:
    pieces: list[torch.Tensor] = []
    total = 0
    for p in latent_paths:
        lat = torch.load(p, map_location="cpu", weights_only=True)
        if lat.ndim == 3 and lat.shape[0] == 1:
            lat = lat[0]
        if lat.ndim != 2 or lat.shape[1] != 32:
            if lat.ndim == 2 and lat.shape[0] == 32:
                lat = lat.transpose(0, 1).contiguous()
            else:
                raise ValueError(f"Unexpected latent shape {tuple(lat.shape)} in {p}")
        pieces.append(lat.float())
        total += int(lat.shape[0])
        if total >= max_frames or total >= min_frames:
            if total >= max_frames:
                break
    concat = torch.cat(pieces, dim=0)
    if concat.shape[0] > max_frames:
        concat = concat[:max_frames]
    return concat


def extract_or_load_refiner_means(
    base_model: TextToLatentRFDiT,
    char_groups: list[str],
    *,
    out_npy: Path = DEFAULT_REFINER_MEAN_NPY,
    force: bool = False,
) -> np.ndarray:
    """Extract (928, 768) ReferenceLatentEncoder masked mean vectors strictly from train utterances."""
    if out_npy.is_file() and not force:
        arr = np.load(out_npy)
        if arr.shape == (len(char_groups), 768):
            print(f"[stage1] Reusing cached Refiner 768-d means from {out_npy}", flush=True)
            return arr.astype(np.float32)

    train_by_char: dict[str, list[dict]] = defaultdict(list)
    char_set = set(char_groups)
    with open(CACHED_TRAINING_MANIFEST_PATH) as f:
        for line in f:
            row = json.loads(line)
            if row["sae_split"] != "train" or row["utterance_split"] != "train":
                continue
            cg = row["character_group"]
            if cg in char_set:
                train_by_char[cg].append(row)

    print(f"[stage1] Extracting Refiner 768-d masked mean for {len(char_groups)} train chars...", flush=True)
    t0 = time.time()
    means = np.zeros((len(char_groups), 768), dtype=np.float32)
    with torch.inference_mode():
        for i, cg in enumerate(char_groups):
            rows = sorted(train_by_char[cg], key=lambda r: r["sample_id"])
            if not rows:
                raise ValueError(f"No train utterances found for character {cg}")
            latent = _load_concat_latent(
                [r["latent_path"] for r in rows],
                min_frames=625,
                max_frames=750,
            )
            ref_state, _ = encode_reference_latents(base_model, latent)
            means[i] = ref_state[0, 0].float().cpu().numpy()
            if (i + 1) % 300 == 0 or (i + 1) == len(char_groups):
                print(f"[stage1]   refiner extract {i + 1}/{len(char_groups)} ({time.time() - t0:.1f}s)", flush=True)

    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, means)
    print(f"[stage1] Saved Refiner 768-d means to {out_npy}", flush=True)
    return means


def utterance_mean_masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    diff = (pred - target) ** 2
    diff = diff.mean(dim=-1)
    weight = valid_mask.float()
    per_sample = (diff * weight).sum(dim=-1) / weight.sum(dim=-1).clamp_min(1.0)
    return per_sample.mean()


class CachedUtteranceDataset(Dataset):
    """Lightweight SSD-backed dataset reading precomputed DACVAE latents and condition tensors."""

    def __init__(self, records: list[dict]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        latent = torch.load(rec["latent_path"], map_location="cpu", weights_only=True)
        if latent.ndim == 3 and latent.shape[0] == 1:
            latent = latent[0]
        if latent.ndim != 2 or latent.shape[1] != 32:
            if latent.ndim == 2 and latent.shape[0] == 32:
                latent = latent.transpose(0, 1).contiguous()
            else:
                raise ValueError(f"Unexpected latent shape {tuple(latent.shape)} in {rec['latent_path']}")
        cond = load_file(rec["condition_path"])
        return {
            "char_idx": int(rec["char_idx"]),
            "band_idx": int(rec["band_idx"]),
            "latent": latent.float(),
            "text": cond["text"],
            "text_mask": cond["text_mask"].bool(),
            "caption": cond["caption"],
            "duration_features": cond["duration_features"].float(),
            "log_frames": cond["log_frames"].float(),
        }


def collate_utterances(batch: list[dict]) -> dict:
    bsz = len(batch)
    max_lat = max(x["latent"].shape[0] for x in batch)
    max_txt = max(x["text"].shape[0] for x in batch)
    max_cap = max(x["caption"].shape[0] for x in batch)
    text_dim = batch[0]["text"].shape[1]
    cap_dim = batch[0]["caption"].shape[1]
    lat_dim = batch[0]["latent"].shape[1]

    char_idx = torch.tensor([x["char_idx"] for x in batch], dtype=torch.long)
    band_idx = torch.tensor([x["band_idx"] for x in batch], dtype=torch.long)
    latents = torch.zeros((bsz, max_lat, lat_dim), dtype=torch.float32)
    latent_mask = torch.zeros((bsz, max_lat), dtype=torch.bool)
    text_state = torch.zeros((bsz, max_txt, text_dim), dtype=torch.bfloat16)
    text_mask = torch.zeros((bsz, max_txt), dtype=torch.bool)
    caption_state = torch.zeros((bsz, max_cap, cap_dim), dtype=torch.bfloat16)
    caption_mask = torch.zeros((bsz, max_cap), dtype=torch.bool)
    duration_features = torch.stack([x["duration_features"] for x in batch], dim=0)
    log_frames = torch.stack([x["log_frames"] for x in batch], dim=0)

    for i, item in enumerate(batch):
        lt = item["latent"].shape[0]
        tt = item["text"].shape[0]
        ct = item["caption"].shape[0]
        latents[i, :lt] = item["latent"]
        latent_mask[i, :lt] = True
        text_state[i, :tt] = item["text"].to(torch.bfloat16)
        text_mask[i, :tt] = item["text_mask"]
        caption_state[i, :ct] = item["caption"].to(torch.bfloat16)

    return {
        "char_idx": char_idx,
        "band_idx": band_idx,
        "latents": latents,
        "latent_mask": latent_mask,
        "text_state": text_state,
        "text_mask": text_mask,
        "caption_state": caption_state,
        "caption_mask": caption_mask,
        "duration_features": duration_features,
        "log_frames": log_frames,
    }


def compute_tempered_band_probs(
    band_to_chars: dict[int, list[int]],
    *,
    alpha: float = 0.7,
) -> tuple[list[int], list[float]]:
    """Compute band sampling probabilities so each char c has P(c) prop (1 / n_band(c))^alpha."""
    bands = sorted(k for k, v in band_to_chars.items() if len(v) > 0)
    raw = [float(len(band_to_chars[b])) ** (1.0 - float(alpha)) for b in bands]
    total = sum(raw)
    probs = [w / total for w in raw]
    return bands, probs


class TemperedF0UtteranceSampler(Sampler[int]):
    """Infinite sampler with per-char sampling weight w(c) prop (1 / n_band(c))^alpha."""

    def __init__(
        self,
        band_to_chars: dict[int, list[int]],
        char_to_record_indices: dict[int, list[int]],
        *,
        alpha: float = 0.7,
        seed: int = 42,
    ) -> None:
        self.bands, self.band_probs = compute_tempered_band_probs(band_to_chars, alpha=alpha)
        self.band_to_chars = band_to_chars
        self.char_to_record_indices = char_to_record_indices
        self.alpha = float(alpha)
        self.rng = random.Random(seed)

    def __iter__(self):
        while True:
            b = self.rng.choices(self.bands, weights=self.band_probs, k=1)[0]
            c = self.rng.choice(self.band_to_chars[b])
            r_idx = self.rng.choice(self.char_to_record_indices[c])
            yield r_idx

    def __len__(self) -> int:
        return 10_000_000


def build_datasets(
    f0_json_path: Path,
    *,
    val_max_utts: int = 256,
    seed: int = 42,
) -> tuple[list[str], list[dict], list[dict], dict[int, list[int]], dict[int, list[int]]]:
    f0_data = json.loads(f0_json_path.read_text())
    char_info = f0_data["characters"]
    char_groups = sorted(char_info.keys())
    char_to_idx = {cg: i for i, cg in enumerate(char_groups)}

    band_to_chars: dict[int, list[int]] = defaultdict(list)
    for cg, idx in char_to_idx.items():
        band_to_chars[int(char_info[cg]["band_idx"])].append(idx)

    train_records: list[dict] = []
    val_by_band: dict[int, list[dict]] = defaultdict(list)

    with open(CACHED_TRAINING_MANIFEST_PATH) as f:
        for line in f:
            row = json.loads(line)
            if row["sae_split"] != "train":
                continue
            cg = row["character_group"]
            if cg not in char_to_idx:
                continue
            cidx = char_to_idx[cg]
            bidx = int(char_info[cg]["band_idx"])
            rec = {
                "sample_id": row["sample_id"],
                "character_group": cg,
                "char_idx": cidx,
                "band_idx": bidx,
                "latent_path": row["latent_path"],
                "condition_path": row["condition_path"],
                "num_frames": int(row["num_frames"]),
            }
            usplit = row["utterance_split"]
            if usplit == "train":
                train_records.append(rec)
            elif usplit == "validation":
                val_by_band[bidx].append(rec)

    char_to_record_indices: dict[int, list[int]] = defaultdict(list)
    for r_idx, rec in enumerate(train_records):
        char_to_record_indices[rec["char_idx"]].append(r_idx)

    for bidx, c_list in list(band_to_chars.items()):
        band_to_chars[bidx] = [c for c in c_list if len(char_to_record_indices[c]) > 0]

    rng = random.Random(seed)
    val_records: list[dict] = []
    per_band = max(1, val_max_utts // len(F0_BANDS))
    for bidx in range(len(F0_BANDS)):
        pool = sorted(val_by_band[bidx], key=lambda r: r["sample_id"])
        rng.shuffle(pool)
        val_records.extend(pool[:per_band])

    return char_groups, train_records, val_records, band_to_chars, char_to_record_indices


def compute_batch_losses(
    base_model: TextToLatentRFDiT,
    bottleneck: CanonicalSpeakerBottleneck,
    batch: dict,
    *,
    device: torch.device,
    dur_weight: float,
    l2_weight: float,
    noise_std: float,
    t_generator: torch.Generator | None = None,
    fixed_noise: torch.Tensor | None = None,
    fixed_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    char_idx = batch["char_idx"].to(device, non_blocking=True)
    x0 = batch["latents"].to(device=device, dtype=torch.bfloat16, non_blocking=True)
    valid_mask = batch["latent_mask"].to(device=device, non_blocking=True)
    text_state = batch["text_state"].to(device=device, dtype=torch.bfloat16, non_blocking=True)
    text_mask = batch["text_mask"].to(device=device, non_blocking=True)
    caption_state = batch["caption_state"].to(device=device, dtype=torch.bfloat16, non_blocking=True)
    caption_mask = batch["caption_mask"].to(device=device, non_blocking=True)
    duration_features = batch["duration_features"].to(device=device, non_blocking=True)
    log_frames = batch["log_frames"].to(device=device, non_blocking=True)

    bsz = x0.shape[0]
    if fixed_t is not None:
        t = fixed_t
    else:
        t = sample_stratified_logit_normal_t(
            batch_size=bsz,
            device=device,
            mean=0.0,
            std=1.0,
            t_min=1e-3,
            t_max=0.999,
        )
    if fixed_noise is not None:
        noise = fixed_noise
    else:
        noise = torch.randn(x0.shape, device=device, dtype=x0.dtype, generator=t_generator)
    x_t = rf_interpolate(x0, noise, t)
    v_target = rf_velocity_target(x0, noise)

    speaker_tokens, u_clean = bottleneck(
        char_idx,
        add_noise=bottleneck.training and noise_std > 0.0,
        noise_std=noise_std,
    )
    speaker_mask = torch.ones((bsz, speaker_tokens.shape[1]), dtype=torch.bool, device=device)
    has_speaker = torch.ones((bsz,), dtype=torch.bool, device=device)
    has_caption = torch.zeros((bsz,), dtype=torch.bool, device=device)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        v_pred = base_model.forward_with_encoded_conditions(
            x_t=x_t,
            t=t,
            text_state=text_state,
            text_mask=text_mask,
            speaker_state=speaker_tokens.to(torch.bfloat16),
            speaker_mask=speaker_mask,
            caption_state=caption_state,
            caption_mask=caption_mask,
            latent_mask=valid_mask,
        )
        dur_pred = base_model.predict_duration_log_frames(
            text_state=text_state,
            text_mask=text_mask,
            speaker_state=speaker_tokens.to(torch.bfloat16),
            speaker_mask=speaker_mask,
            duration_features=duration_features,
            has_speaker=has_speaker,
            caption_state=caption_state,
            caption_mask=caption_mask,
            has_caption=has_caption,
            detach_condition=False,
        )

    rf_loss = utterance_mean_masked_mse(v_pred.float(), v_target.float(), valid_mask)
    dur_loss = F.huber_loss(dur_pred.float(), log_frames.float(), delta=0.1, reduction="mean")
    l2_loss = (u_clean.float() ** 2).mean()
    total_loss = rf_loss + float(dur_weight) * dur_loss + float(l2_weight) * l2_loss

    rms_stats = bottleneck.token_rms_summary(speaker_tokens)
    metrics = {
        "total": float(total_loss.detach().item()),
        "rf": float(rf_loss.detach().item()),
        "dur": float(dur_loss.detach().item()),
        "l2": float(l2_loss.detach().item()),
        **rms_stats,
    }
    return total_loss, metrics


@torch.no_grad()
def evaluate_validation(
    base_model: TextToLatentRFDiT,
    bottleneck: CanonicalSpeakerBottleneck,
    val_loader: DataLoader,
    *,
    device: torch.device,
    dur_weight: float,
    l2_weight: float,
) -> dict[str, float]:
    was_training = bottleneck.training
    bottleneck.eval()
    prev_gc = base_model.gradient_checkpointing
    base_model.gradient_checkpointing = False

    gen = torch.Generator(device=device).manual_seed(2026)
    totals = defaultdict(float)
    n_batches = 0
    for batch in val_loader:
        bsz = batch["latents"].shape[0]
        u = (torch.arange(bsz, device=device, dtype=torch.float32) + 0.5) / float(bsz)
        z = torch.erfinv(2.0 * u.clamp(1e-6, 1.0 - 1e-6) - 1.0) * (2.0**0.5)
        fixed_t = torch.sigmoid(z).clamp(1e-3, 0.999)
        fixed_noise = torch.randn(
            batch["latents"].shape,
            device=device,
            dtype=torch.bfloat16,
            generator=gen,
        )
        _, metrics = compute_batch_losses(
            base_model,
            bottleneck,
            batch,
            device=device,
            dur_weight=dur_weight,
            l2_weight=l2_weight,
            noise_std=0.0,
            fixed_t=fixed_t,
            fixed_noise=fixed_noise,
        )
        for k, v in metrics.items():
            totals[k] += v
        n_batches += 1

    base_model.gradient_checkpointing = prev_gc
    if was_training:
        bottleneck.train()

    return {k: round(v / max(1, n_batches), 5) for k, v in totals.items()}


def cosine_lr_lambda(step: int, *, warmup_steps: int, total_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_stage1(
    *,
    steps: int = 4500,
    micro_batch_size: int = 32,
    grad_accum: int = 1,
    f0_alpha: float = 0.7,
    lr_decoder: float = 1.5e-3,
    lr_codes: float = 8e-3,
    warmup_steps: int = 300,
    noise_std: float = 0.08,
    noise_warmup_steps: int = 300,
    dur_weight: float = 0.1,
    l2_weight: float = 5e-4,
    warmstart_rms: float = 0.25,
    val_interval: int = 500,
    log_interval: int = 50,
    num_workers: int = 4,
    gradient_checkpointing: bool = False,
    seed: int = 42,
    f0_json: Path = DEFAULT_F0_JSON,
    anchor_npz: Path = DEFAULT_ANCHOR_NPZ,
    refiner_mean_npy: Path = DEFAULT_REFINER_MEAN_NPY,
    out_dir: Path = STAGE1_DIR,
    resume_ckpt: Path | None = None,
    start_step: int = 0,
) -> dict:
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed + int(start_step))
    np.random.seed(seed + int(start_step))
    random.seed(seed + int(start_step))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[stage1] Loading datasets & F0 weights from {f0_json} (alpha={f0_alpha})...", flush=True)
    char_groups, train_records, val_records, band_to_chars, char_to_recs = build_datasets(
        f0_json, val_max_utts=256, seed=seed
    )
    print(
        f"[stage1] chars={len(char_groups)} train_utts={len(train_records)} val_utts={len(val_records)}",
        flush=True,
    )

    print("[stage1] Loading frozen Irodori-TTS-v4.1-Small...", flush=True)
    base_model = load_frozen_base_model(device=device, gradient_checkpointing=gradient_checkpointing)

    refiner_means = extract_or_load_refiner_means(
        base_model,
        char_groups,
        out_npy=refiner_mean_npy,
    )
    code_init, pca_warmstart_meta = compute_pca64_warmstart(
        refiner_means,
        latent_dim=64,
        target_rms=warmstart_rms,
    )
    print(f"[stage1] Refiner-PCA64 warm-start: {pca_warmstart_meta}", flush=True)

    train_ds = CachedUtteranceDataset(train_records)
    val_ds = CachedUtteranceDataset(val_records)
    sampler = TemperedF0UtteranceSampler(
        band_to_chars,
        char_to_recs,
        alpha=f0_alpha,
        seed=seed + int(start_step),
    )
    target_band_probs = {
        F0_BANDS[b][0]: round(p, 4) for b, p in zip(sampler.bands, sampler.band_probs, strict=True)
    }
    print(f"[stage1] Target tempered band probs (alpha={f0_alpha}): {target_band_probs}", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=micro_batch_size,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_utterances,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(micro_batch_size, 24),
        shuffle=False,
        num_workers=max(1, num_workers // 2),
        collate_fn=collate_utterances,
        pin_memory=True,
    )

    anchor_mean = np.load(anchor_npz)["mean"]
    if resume_ckpt is not None and resume_ckpt.is_file():
        print(f"[stage1] Resuming bottleneck from {resume_ckpt} (start_step={start_step})...", flush=True)
        bottleneck, loaded_cgs, _ = CanonicalSpeakerBottleneck.load_checkpoint(
            resume_ckpt, device=device
        )
        if loaded_cgs and loaded_cgs != char_groups:
            raise ValueError("Character group ordering mismatch when resuming checkpoint.")
        bottleneck.cfg.noise_std = noise_std
    else:
        cfg = BottleneckConfig(
            num_chars=len(char_groups),
            noise_std=noise_std,
            code_init_std=warmstart_rms,
        )
        bottleneck = CanonicalSpeakerBottleneck(
            cfg=cfg,
            mean_anchor=anchor_mean,
            code_init=code_init,
        ).to(device)
    bottleneck.train()

    decoder_params = [p for n, p in bottleneck.named_parameters() if n != "char_codes.weight"]
    code_params = [bottleneck.char_codes.weight]
    opt_decoder = torch.optim.AdamW(
        decoder_params, lr=lr_decoder, weight_decay=1e-4, betas=(0.9, 0.95)
    )
    opt_codes = torch.optim.AdamW(
        code_params, lr=lr_codes, weight_decay=0.0, betas=(0.9, 0.99)
    )

    def _lr_fn(local_s: int) -> float:
        gs = int(start_step) + int(local_s)
        base = cosine_lr_lambda(gs, warmup_steps=warmup_steps, total_steps=steps)
        if start_step > 0 and local_s < 50:
            return base * (float(local_s + 1) / 50.0)
        return base

    sched_decoder = torch.optim.lr_scheduler.LambdaLR(opt_decoder, lr_lambda=_lr_fn)
    sched_codes = torch.optim.lr_scheduler.LambdaLR(opt_codes, lr_lambda=_lr_fn)

    init_val = evaluate_validation(
        base_model,
        bottleneck,
        val_loader,
        device=device,
        dur_weight=dur_weight,
        l2_weight=l2_weight,
    )
    print(f"[stage1] step={start_step} val={init_val}", flush=True)

    history: list[dict] = [{"step": int(start_step), "split": "val", **init_val}]
    best_val_rf = float(init_val["rf"])
    best_step = int(start_step)
    best_ckpt = out_dir / "decoder_and_codes_best.pt"
    final_ckpt = out_dir / "decoder_and_codes.pt"
    best_dec_ckpt = out_dir / "decoder_only_best.pt"
    final_dec_ckpt = out_dir / "decoder_only.pt"
    if start_step == 0:
        bottleneck.save_checkpoint(best_ckpt, char_groups=char_groups, extra={"step": 0, "val": init_val})
        bottleneck.save_decoder_only(best_dec_ckpt, extra={"step": 0, "val": init_val})

    train_iter = iter(train_loader)
    t_start = time.time()
    t_window = time.time()
    window_metrics: dict[str, float] = defaultdict(float)
    band_hits = np.zeros(len(F0_BANDS), dtype=np.int64)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(int(start_step) + 1, steps + 1):
        opt_decoder.zero_grad(set_to_none=True)
        opt_codes.zero_grad(set_to_none=True)
        cur_noise_std = (
            noise_std
            if step > noise_warmup_steps
            else noise_std * (step / max(1, noise_warmup_steps))
        )
        step_metrics: dict[str, float] = defaultdict(float)

        for _ in range(grad_accum):
            batch = next(train_iter)
            for b in batch["band_idx"].tolist():
                band_hits[b] += 1
            loss, m = compute_batch_losses(
                base_model,
                bottleneck,
                batch,
                device=device,
                dur_weight=dur_weight,
                l2_weight=l2_weight,
                noise_std=cur_noise_std,
            )
            (loss / float(grad_accum)).backward()
            for k, v in m.items():
                step_metrics[k] += v / float(grad_accum)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(bottleneck.parameters(), 1.0).item())
        opt_decoder.step()
        opt_codes.step()
        sched_decoder.step()
        sched_codes.step()

        for k, v in step_metrics.items():
            window_metrics[k] += v

        if step % log_interval == 0 or step == 1:
            denom = 1.0 if step == 1 else float(log_interval)
            avg = {k: round(v / denom, 5) for k, v in window_metrics.items()}
            if step == 1:
                avg = {k: round(v, 5) for k, v in step_metrics.items()}
            codes_std = float(bottleneck.char_codes.weight.detach().std().item())
            dt = time.time() - t_window
            t_window = time.time()
            peak_gb = (
                round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
                if torch.cuda.is_available()
                else 0.0
            )
            print(
                f"[stage1] step={step}/{steps} rf={avg['rf']:.4f} dur={avg['dur']:.4f} "
                f"l2={avg['l2']:.4f} tok0_rms={avg['tok0_rms']:.3f} body_rms={avg['body_rms_mean']:.3f} "
                f"code_std={codes_std:.3f} gnorm={grad_norm:.2f} peak_vram={peak_gb}GB "
                f"({dt:.1f}s)",
                flush=True,
            )
            history.append(
                {
                    "step": step,
                    "split": "train",
                    "elapsed_sec": round(time.time() - t_start, 2),
                    "code_std": round(codes_std, 5),
                    "grad_norm": round(grad_norm, 4),
                    "lr_decoder": opt_decoder.param_groups[0]["lr"],
                    "lr_codes": opt_codes.param_groups[0]["lr"],
                    **avg,
                }
            )
            window_metrics.clear()

        if step % val_interval == 0 or step == steps:
            val_m = evaluate_validation(
                base_model,
                bottleneck,
                val_loader,
                device=device,
                dur_weight=dur_weight,
                l2_weight=l2_weight,
            )
            codes_std = float(bottleneck.char_codes.weight.detach().std().item())
            val_m["code_std"] = round(codes_std, 5)
            print(f"[stage1] >>> step={step} val={val_m}", flush=True)
            history.append(
                {
                    "step": step,
                    "split": "val",
                    "elapsed_sec": round(time.time() - t_start, 2),
                    **val_m,
                }
            )
            if val_m["rf"] < best_val_rf:
                best_val_rf = val_m["rf"]
                best_step = step
                bottleneck.save_checkpoint(
                    best_ckpt,
                    char_groups=char_groups,
                    extra={"step": step, "val": val_m},
                )
                bottleneck.save_decoder_only(
                    best_dec_ckpt,
                    extra={"step": step, "val": val_m},
                )

    total_sec = round(time.time() - t_start, 2)
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    band_total = int(band_hits.sum())
    band_sample_ratios = {
        F0_BANDS[i][0]: round(float(band_hits[i]) / max(1, band_total), 4)
        for i in range(len(F0_BANDS))
    }

    summary = {
        "steps": steps,
        "micro_batch_size": micro_batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": micro_batch_size * grad_accum,
        "total_samples": steps * micro_batch_size * grad_accum,
        "f0_alpha": f0_alpha,
        "target_band_probs": target_band_probs,
        "lr_decoder": lr_decoder,
        "lr_codes": lr_codes,
        "warmup_steps": warmup_steps,
        "noise_std": noise_std,
        "noise_warmup_steps": noise_warmup_steps,
        "dur_weight": dur_weight,
        "l2_weight": l2_weight,
        "pca_warmstart": pca_warmstart_meta,
        "elapsed_sec": total_sec,
        "peak_vram_gb": peak_vram_gb,
        "best_val_rf": best_val_rf,
        "best_step": best_step,
        "init_val": init_val,
        "final_val": history[-1],
        "sampled_band_ratios": band_sample_ratios,
        "history": history,
    }
    bottleneck.save_checkpoint(
        final_ckpt,
        char_groups=char_groups,
        extra={"step": steps, "summary": {k: v for k, v in summary.items() if k != "history"}},
    )
    bottleneck.save_decoder_only(
        final_dec_ckpt,
        extra={"step": steps, "summary": {k: v for k, v in summary.items() if k != "history"}},
    )
    (out_dir / "train_history.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        f"[stage1] Done in {total_sec}s! peak_vram={peak_vram_gb}GB "
        f"best_val_rf={best_val_rf:.5f} @ step {best_step}. Saved {final_ckpt}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 CanonicalSpeakerBottleneck (exp/003).")
    parser.add_argument("--steps", type=int, default=4500)
    parser.add_argument("--micro-batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--f0-alpha", type=float, default=0.7)
    parser.add_argument("--lr-decoder", type=float, default=1.5e-3)
    parser.add_argument("--lr-codes", type=float, default=8e-3)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--noise-std", type=float, default=0.08)
    parser.add_argument("--noise-warmup-steps", type=int, default=300)
    parser.add_argument("--dur-weight", type=float, default=0.1)
    parser.add_argument("--l2-weight", type=float, default=5e-4)
    parser.add_argument("--warmstart-rms", type=float, default=0.25)
    parser.add_argument("--val-interval", type=int, default=500)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=STAGE1_DIR)
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    parser.add_argument("--start-step", type=int, default=0)
    args = parser.parse_args()
    train_stage1(
        steps=args.steps,
        micro_batch_size=args.micro_batch_size,
        grad_accum=args.grad_accum,
        f0_alpha=args.f0_alpha,
        lr_decoder=args.lr_decoder,
        lr_codes=args.lr_codes,
        warmup_steps=args.warmup_steps,
        noise_std=args.noise_std,
        noise_warmup_steps=args.noise_warmup_steps,
        dur_weight=args.dur_weight,
        l2_weight=args.l2_weight,
        warmstart_rms=args.warmstart_rms,
        val_interval=args.val_interval,
        log_interval=args.log_interval,
        num_workers=args.num_workers,
        gradient_checkpointing=args.grad_ckpt,
        seed=args.seed,
        out_dir=args.out_dir,
        resume_ckpt=args.resume_ckpt,
        start_step=args.start_step,
    )


if __name__ == "__main__":
    main()
