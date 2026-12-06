"""Clean inference & steering runtime API for Irodori-TTS-Palette.

Built on top of the frozen canonical `exp/008` Disentangled Matryoshka Dictionary
and the calibrated `exp/010` Zero-Shot Encoder + Probe-TVD v2 Refiner.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import numpy as np
import soundfile as sf
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from exp.lib.data import load_frozen_codec, load_frozen_teacher
from exp.lib.io import DEFAULT_DATASET_ROOT, read_json
from exp.lib.steering_eval import (
    apply_bipolar_delta,
    extract_voiced_acoustics,
    transform_orthogonal_concepts,
)
from exp.lib.synthesis import save_wav, synthesize_from_tokens
from exp.lib.zero_shot import FrozenPaletteDecoder, PaletteZeroShotEncoder, ProbeTVDRefiner
from irodori_tts.palette_runtime import encode_reference

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DICTIONARY_CKPT = (
    REPO_ROOT / "exp/008_fullscale_disentangled_dictionary/checkpoints/joint_fullscale.safetensors"
)
DEFAULT_CONCEPT_STATS = REPO_ROOT / "exp/008_fullscale_disentangled_dictionary/concept_stats.json"
DEFAULT_ENCODER_CKPT = (
    REPO_ROOT / "exp/010_calibrated_zero_shot_and_ttr/checkpoints/zs_encoder_best.safetensors"
)
DEFAULT_ENCODER_CONFIG = REPO_ROOT / "exp/010_calibrated_zero_shot_and_ttr/config.json"

# Canonical 4-axis bipolar layout: (name, pos_idx, neg_idx)
BIPOLAR_AXES: dict[str, tuple[int, int]] = {
    "pitch": (0, 1),
    "brightness": (2, 3),
    "breathiness": (4, 5),
    "expressiveness": (6, 7),
}


def compute_bipolar_unit_steps(z_joint: torch.Tensor) -> dict[str, float]:
    """Calibrate symmetric bipolar slider unit step (`0.85 * std`, clamped `[0.28, 0.55]`)."""
    steps: dict[str, float] = {}
    for name, (pos_i, neg_i) in BIPOLAR_AXES.items():
        s = z_joint[:, pos_i] - z_joint[:, neg_i]
        steps[name] = float(max(0.28, min(0.55, 0.85 * float(s.std().item()))))
    return steps


@dataclass
class VoiceCode:
    """Editable sparse voice representation (`k=8 Macro + k=24 Fine`) decoded to 8 speaker tokens."""

    z_full: torch.Tensor  # (768,) fp32
    tokens_coarse: torch.Tensor  # (8, 768) fp32
    tokens_full: torch.Tensor  # (8, 768) fp32
    u_macro: torch.Tensor | None = None  # (64,) fp32
    u_fine: torch.Tensor | None = None  # (704,) fp32
    s_bipolar: torch.Tensor | None = None  # (4,) fp32
    mode: str = "fast"
    elapsed_ms: float = 0.0
    num_clips: int = 1
    steering: dict[str, float] = field(
        default_factory=lambda: {"pitch": 0.0, "brightness": 0.0, "breathiness": 0.0, "expressiveness": 0.0}
    )
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def bipolar_values(self) -> dict[str, float]:
        return {
            name: round(float((self.z_full[pos_i] - self.z_full[neg_i]).item()), 4)
            for name, (pos_i, neg_i) in BIPOLAR_AXES.items()
        }

    def to(self, device: str | torch.device) -> VoiceCode:
        return VoiceCode(
            z_full=self.z_full.to(device),
            tokens_coarse=self.tokens_coarse.to(device),
            tokens_full=self.tokens_full.to(device),
            u_macro=self.u_macro.to(device) if self.u_macro is not None else None,
            u_fine=self.u_fine.to(device) if self.u_fine is not None else None,
            s_bipolar=self.s_bipolar.to(device) if self.s_bipolar is not None else None,
            mode=self.mode,
            elapsed_ms=self.elapsed_ms,
            num_clips=self.num_clips,
            steering=dict(self.steering),
            metadata=dict(self.metadata),
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            "z_full": self.z_full.detach().cpu().float().contiguous(),
            "tokens_coarse": self.tokens_coarse.detach().cpu().float().contiguous(),
            "tokens_full": self.tokens_full.detach().cpu().float().contiguous(),
        }
        if self.u_macro is not None:
            tensors["u_macro"] = self.u_macro.detach().cpu().float().contiguous()
        if self.u_fine is not None:
            tensors["u_fine"] = self.u_fine.detach().cpu().float().contiguous()
        if self.s_bipolar is not None:
            tensors["s_bipolar"] = self.s_bipolar.detach().cpu().float().contiguous()
        meta = {
            "mode": str(self.mode),
            "elapsed_ms": str(round(float(self.elapsed_ms), 2)),
            "num_clips": str(int(self.num_clips)),
            "steering": json.dumps(self.steering, ensure_ascii=False),
            "metadata": json.dumps(self.metadata, ensure_ascii=False),
        }
        save_file(tensors, str(out), metadata=meta)
        return out

    @classmethod
    def load(cls, path: str | Path, *, device: str | torch.device = "cpu") -> VoiceCode:
        p = Path(path)
        tensors = load_file(str(p), device=str(device))
        meta: dict[str, str] = {}
        with safe_open(str(p), framework="pt", device="cpu") as f:
            raw_meta = f.metadata()
            if raw_meta:
                meta = dict(raw_meta)
        return cls(
            z_full=tensors["z_full"].float(),
            tokens_coarse=tensors["tokens_coarse"].float(),
            tokens_full=tensors["tokens_full"].float(),
            u_macro=tensors.get("u_macro"),
            u_fine=tensors.get("u_fine"),
            s_bipolar=tensors.get("s_bipolar"),
            mode=meta.get("mode", "fast"),
            elapsed_ms=float(meta.get("elapsed_ms", 0.0)),
            num_clips=int(meta.get("num_clips", 1)),
            steering=json.loads(meta["steering"])
            if "steering" in meta
            else {"pitch": 0.0, "brightness": 0.0, "breathiness": 0.0, "expressiveness": 0.0},
            metadata=json.loads(meta["metadata"]) if "metadata" in meta else {},
        )


def steer_voice_code(
    voice: VoiceCode,
    decoder: FrozenPaletteDecoder,
    axis_unit_steps: dict[str, float],
    *,
    pitch: float = 0.0,
    brightness: float = 0.0,
    breathiness: float = 0.0,
    expressiveness: float = 0.0,
) -> VoiceCode:
    """Immutably steer a `VoiceCode` along the 4 orthogonal bipolar axes and re-decode."""
    deltas = {
        "pitch": float(pitch),
        "brightness": float(brightness),
        "breathiness": float(breathiness),
        "expressiveness": float(expressiveness),
    }
    device = decoder.proj.device
    z_mod = voice.z_full.to(device=device, dtype=torch.float32).clone()
    for name, alpha in deltas.items():
        if alpha != 0.0:
            pos_i, neg_i = BIPOLAR_AXES[name]
            z_mod = apply_bipolar_delta(z_mod, pos_i, neg_i, alpha * axis_unit_steps[name])

    with torch.no_grad():
        tok_f = decoder.decode_sparse(z_mod[None])[0]
        z_c = z_mod.clone()
        z_c[decoder.macro_features :] = 0.0
        tok_c = decoder.decode_sparse(z_c[None])[0]

    new_steering = {k: round(float(voice.steering.get(k, 0.0) + deltas[k]), 4) for k in deltas}
    return VoiceCode(
        z_full=z_mod.detach(),
        tokens_coarse=tok_c.detach(),
        tokens_full=tok_f.detach(),
        # Steering directly edits `z_full`, so pre-steer raw logits are intentionally cleared.
        u_macro=None,
        u_fine=None,
        s_bipolar=None,
        mode=voice.mode,
        elapsed_ms=voice.elapsed_ms,
        num_clips=voice.num_clips,
        steering=new_steering,
        metadata=dict(voice.metadata),
    )


def apply_sparse_edits(
    voice: VoiceCode,
    decoder: FrozenPaletteDecoder,
    feature_overrides: dict[int, float],
) -> VoiceCode:
    """Immutably override arbitrary sparse feature activations (`0..767`) and re-decode.

    For guided bipolar slots (`0..7`), setting a pole positive automatically zeroes its opposite pole
    to preserve the zero opposite-pole co-activation invariant.
    """
    device = decoder.proj.device
    z_mod = voice.z_full.to(device=device, dtype=torch.float32).clone()
    total_features = int(z_mod.numel())
    for raw_idx, raw_val in feature_overrides.items():
        idx = int(raw_idx)
        if idx < 0 or idx >= total_features:
            raise ValueError(f"Feature index {idx} out of range [0, {total_features - 1}]")
        val = max(float(raw_val), 0.0)
        z_mod[idx] = val
        if idx < 2 * decoder.num_bipolar_pairs and val > 0.0:
            z_mod[idx ^ 1] = 0.0

    with torch.no_grad():
        tok_f = decoder.decode_sparse(z_mod[None])[0]
        z_c = z_mod.clone()
        z_c[decoder.macro_features :] = 0.0
        tok_c = decoder.decode_sparse(z_c[None])[0]

    return VoiceCode(
        z_full=z_mod.detach(),
        tokens_coarse=tok_c.detach(),
        tokens_full=tok_f.detach(),
        u_macro=None,
        u_fine=None,
        s_bipolar=None,
        mode=voice.mode,
        elapsed_ms=voice.elapsed_ms,
        num_clips=voice.num_clips,
        steering=dict(voice.steering),
        metadata=dict(voice.metadata),
    )


class PaletteEngine:
    """Transcript-free voice cloning, 4-axis interpretable voice steering, and TTS synthesis."""

    def __init__(
        self,
        *,
        teacher,
        tokenizer,
        codec,
        decoder: FrozenPaletteDecoder,
        encoder: PaletteZeroShotEncoder,
        concept_stats: dict,
        axis_unit_steps: dict[str, float],
        ttr_config: dict,
        seed: int = 20261206,
        max_ref_tokens: int = 126,
    ):
        self.teacher = teacher
        self.tokenizer = tokenizer
        self.codec = codec
        self.decoder = decoder.eval()
        self.encoder = encoder.eval()
        self.concept_stats = concept_stats
        self.axis_unit_steps = dict(axis_unit_steps)
        self.ttr_config = dict(ttr_config)
        self.seed = int(seed)
        self.max_ref_tokens = int(max_ref_tokens)
        self.device = decoder.proj.device
        self._refiner: ProbeTVDRefiner | None = None

    @classmethod
    def from_checkpoints(
        cls,
        *,
        dictionary_ckpt: str | Path = DEFAULT_DICTIONARY_CKPT,
        encoder_ckpt: str | Path = DEFAULT_ENCODER_CKPT,
        encoder_config: str | Path = DEFAULT_ENCODER_CONFIG,
        concept_stats: str | Path = DEFAULT_CONCEPT_STATS,
        dataset_root: str | Path = DEFAULT_DATASET_ROOT,
        base_ckpt: str | Path | None = None,
        codec_ckpt: str | Path | None = None,
        device: str = "cuda",
        precision: str = "bf16",
        load_codec: bool = True,
    ) -> PaletteEngine:
        cfg = read_json(Path(encoder_config))
        cstats = read_json(Path(concept_stats))
        j008 = load_file(str(dictionary_ckpt))
        decoder = (
            FrozenPaletteDecoder(
                dictionary=j008["dictionary"],
                proj=j008["proj"],
                effective_bias=j008["effective_bias"],
                macro_features=64,
                k_macro=8,
                k_fine=24,
                num_bipolar_pairs=4,
                target_rms=0.75,
                rms_headroom=0.25,
            )
            .to(device)
            .eval()
        )
        axis_unit_steps = compute_bipolar_unit_steps(j008["z_full"])

        encoder = PaletteZeroShotEncoder(**cfg["encoder"]).to(device).eval()
        encoder.load_state_dict(load_file(str(encoder_ckpt)))

        # Read only cache.json asset pointers (avoids parsing 42k-row training manifest at startup)
        ds_root = Path(dataset_root)
        pointer_stub = None
        if base_ckpt is None or (load_codec and codec_ckpt is None):
            pointer_stub = SimpleNamespace(pointer=read_json(ds_root / "cache.json"))

        if base_ckpt is not None:
            from irodori_tts.palette_runtime import load_base

            teacher, tokenizer = load_base(Path(base_ckpt), device=device, precision=precision)
            teacher.gradient_checkpointing = False
            teacher.requires_grad_(False).eval()
        else:
            teacher, tokenizer = load_frozen_teacher(pointer_stub, precision=precision, device=device)

        if not load_codec:
            codec = None
        elif codec_ckpt is not None:
            from irodori_tts.codec import DACVAECodec

            codec = DACVAECodec.load(Path(codec_ckpt), device=device, dtype=torch.float32)
        else:
            codec = load_frozen_codec(pointer_stub, device=device)

        return cls(
            teacher=teacher,
            tokenizer=tokenizer,
            codec=codec,
            decoder=decoder,
            encoder=encoder,
            concept_stats=cstats,
            axis_unit_steps=axis_unit_steps,
            ttr_config=cfg["ttr"],
            seed=cfg["seed"],
        )

    @property
    def refiner(self) -> ProbeTVDRefiner:
        if self._refiner is None:
            self._refiner = ProbeTVDRefiner(
                self.teacher,
                self.tokenizer,
                self.decoder,
                rollout_steps=self.ttr_config["rollout_steps"],
                timesteps=tuple(self.ttr_config["timesteps"]),
                seed=self.seed + 55,
            )
        return self._refiner

    def _extract_audio_ref(self, wav_path: str | Path, *, max_seconds: float = 6.0) -> tuple[torch.Tensor, torch.Tensor]:
        if self.codec is None:
            raise RuntimeError("Codec is not loaded. Initialize PaletteEngine with load_codec=True.")
        if max_seconds <= 0.0:
            raise ValueError(f"max_seconds must be positive, got {max_seconds}")
        wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = wav.mean(axis=1)
        max_samples = int(round(sr * max_seconds))
        mono_trim = mono[:max_samples]
        dur_s = len(mono_trim) / max(sr, 1)
        if dur_s < 0.2:
            raise ValueError(
                f"Reference audio {wav_path} is too short ({dur_s:.3f}s); at least 0.20s is required."
            )

        # 5D voiced acoustic anchor (exact match to training/cache preprocessing)
        va = extract_voiced_acoustics(mono_trim, sr)
        z_ac, m_ac, _ = transform_orthogonal_concepts([va], self.concept_stats, clip_z=3.0)
        valid = float(m_ac[0].all())
        a_ref = torch.tensor(
            [float(z_ac[0, i] * valid) for i in range(4)] + [valid],
            dtype=torch.float32,
            device=self.device,
        )

        # DACVAE latent -> teacher speaker encoder reference tokens
        wav_t = torch.from_numpy(mono_trim).unsqueeze(0)  # (1, T)
        with torch.inference_mode():
            lat = self.codec.encode_waveform(wav_t, sample_rate=sr)  # (1, T_lat, D_lat)
            s_ref = encode_reference(self.teacher, lat)[0, : self.max_ref_tokens]  # (S, 768)
        return s_ref, a_ref

    def encode_reference_states(
        self,
        ref_states: Sequence[torch.Tensor],
        a_refs: Sequence[torch.Tensor],
        *,
        mode: str = "fast",
        ttr_steps: int | None = None,
    ) -> VoiceCode:
        """Encode 1 or more pre-extracted `(S_i, 768)` reference states + 5D `a_ref` into a `VoiceCode`.

        - `mode="fast"`: ~3 ms single-clip (or <10 ms multi-clip latent average of `(h_macro, h_fine, s_bipolar)`).
        - `mode="refined"`: ~530 ms Probe-TVD v2 refinement initialized from the encoded logits.
        """
        if mode not in ("fast", "refined"):
            raise ValueError(f"Unsupported mode={mode!r}; expected 'fast' or 'refined'")
        if len(ref_states) == 0:
            raise ValueError("ref_states must be non-empty")
        if len(ref_states) != len(a_refs):
            raise ValueError(f"ref_states ({len(ref_states)}) and a_refs ({len(a_refs)}) must have equal length")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        n = len(ref_states)
        max_len = max(int(s.shape[0]) for s in ref_states)
        dim = int(ref_states[0].shape[-1])
        s_batch = torch.zeros((n, max_len, dim), device=self.device, dtype=torch.float32)
        m_batch = torch.zeros((n, max_len), device=self.device, dtype=torch.bool)
        a_batch = torch.stack([a.to(device=self.device, dtype=torch.float32) for a in a_refs], dim=0)
        for i, s in enumerate(ref_states):
            L = int(s.shape[0])
            s_batch[i, :L] = s.to(device=self.device, dtype=torch.float32)
            m_batch[i, :L] = True

        # Valid-masked acoustic average across clips (handles unvoiced primary clip cleanly)
        valid_w = (a_batch[:, 4:5] > 0.5).float()
        valid_sum = valid_w.sum(dim=0, keepdim=True)
        if float(valid_sum.item()) > 0.0:
            a_avg = torch.cat(
                [(a_batch[:, :4] * valid_w).sum(dim=0, keepdim=True) / valid_sum, torch.ones((1, 1), device=self.device)],
                dim=-1,
            )
        else:
            a_avg = torch.zeros((1, 5), device=self.device, dtype=torch.float32)

        with torch.no_grad():
            u_m_all, u_f_all, h_m_all, h_f_all, s_b_all = self.encoder(
                s_batch, m_batch, a_batch, self.decoder, return_bipolar_s=True
            )
            if n == 1:
                u_m = u_m_all
                u_f = u_f_all
                s_b = s_b_all
            else:
                # Latent-space pooling preserves exact Top-K sparsity and bipolar calibration.
                h_m_avg = h_m_all.mean(dim=0, keepdim=True)
                h_f_avg = h_f_all.mean(dim=0, keepdim=True)
                s_b_avg = s_b_all.mean(dim=0, keepdim=True) if s_b_all is not None else None
                u_m, u_f = self.encoder.logits_from_latents(h_m_avg, h_f_avg, s_b_avg, self.decoder, a_ref=a_avg)
                s_b = s_b_avg
            tok_c, tok_f, z_f = self.decoder.decode_logits(u_m, u_f, ste=False)
            bip_tau = F.softplus(self.encoder.bipolar_eta).detach() if self.encoder.antisymmetric_bipolar else None

        if mode == "fast":
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return VoiceCode(
                z_full=z_f[0].detach(),
                tokens_coarse=tok_c[0].detach(),
                tokens_full=tok_f[0].detach(),
                u_macro=u_m[0].detach(),
                u_fine=u_f[0].detach(),
                s_bipolar=s_b[0].detach() if s_b is not None else None,
                mode="fast" if n == 1 else f"fast_{n}clip",
                elapsed_ms=round(elapsed_ms, 2),
                num_clips=n,
            )

        # Refined mode: Probe-TVD v2 against primary clip (index 0) using valid-averaged acoustic anchor
        ttr = self.ttr_config
        res = self.refiner.refine_v2(
            ref_states[0],
            a_avg[0],
            u_m[0],
            u_f[0],
            s_bipolar_0=s_b[0] if s_b is not None else None,
            bipolar_tau=bip_tau,
            steps=int(ttr_steps) if ttr_steps is not None else int(ttr["steps"]),
            adapt_steps=int(ttr["adapt_steps"]),
            lr=float(ttr["lr"]),
            bipolar_lr_scale=float(ttr["bipolar_lr_scale"]),
            cfg_scale=float(ttr["cfg_scale"]),
            fine_candidate_k=int(ttr["fine_candidate_k"]),
            fine_candidate_scale=float(ttr["fine_candidate_scale"]),
            macro_candidate_k=int(ttr["macro_candidate_k"]),
            macro_candidate_scale=float(ttr["macro_candidate_scale"]),
            trust_weight=float(ttr["trust_weight"]),
            norm_floor_weight=float(ttr["norm_floor_weight"]),
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return VoiceCode(
            z_full=res["z_full"].detach(),
            tokens_coarse=res["tokens_coarse"].detach(),
            tokens_full=res["tokens_full"].detach(),
            u_macro=res["u_macro"].detach() if res.get("u_macro") is not None else None,
            u_fine=res["u_fine"].detach() if res.get("u_fine") is not None else None,
            s_bipolar=res["s_bipolar"].detach() if res.get("s_bipolar") is not None else None,
            mode="refined" if n == 1 else f"refined_{n}clip",
            elapsed_ms=round(elapsed_ms, 2),
            num_clips=n,
            metadata={"best_step": int(res["best_step"]), "ttr_ms": float(res["elapsed_ms"])},
        )

    def encode_wavs(
        self,
        wav_paths: str | Path | Sequence[str | Path],
        *,
        mode: str = "fast",
        ttr_steps: int | None = None,
        max_seconds: float = 6.0,
    ) -> VoiceCode:
        """Encode one or more reference audio files (WAV/FLAC) into an editable `VoiceCode`."""
        paths = [Path(wav_paths)] if isinstance(wav_paths, (str, Path)) else [Path(p) for p in wav_paths]
        states, a_refs = [], []
        for p in paths:
            s_ref, a_ref = self._extract_audio_ref(p, max_seconds=max_seconds)
            states.append(s_ref)
            a_refs.append(a_ref)
        vc = self.encode_reference_states(states, a_refs, mode=mode, ttr_steps=ttr_steps)
        vc.metadata["reference_files"] = [str(p) for p in paths]
        return vc

    def steer(
        self,
        voice: VoiceCode,
        *,
        pitch: float = 0.0,
        brightness: float = 0.0,
        breathiness: float = 0.0,
        expressiveness: float = 0.0,
    ) -> VoiceCode:
        """Apply calibrated 4-axis voice sliders (`alpha` in ~[-2.0, +2.0]) and return a new `VoiceCode`."""
        return steer_voice_code(
            voice,
            self.decoder,
            self.axis_unit_steps,
            pitch=pitch,
            brightness=brightness,
            breathiness=breathiness,
            expressiveness=expressiveness,
        )

    def edit_features(self, voice: VoiceCode, feature_overrides: dict[int, float]) -> VoiceCode:
        """Override arbitrary sparse feature activations (`0..767`) and return a new `VoiceCode`."""
        return apply_sparse_edits(voice, self.decoder, feature_overrides)

    def synthesize(
        self,
        text: str,
        voice: VoiceCode,
        *,
        seed: int = 42,
        steps: int = 32,
        cfg_scale: float = 3.0,
        max_seconds: float = 12.0,
        use_coarse: bool = False,
        fixed_frames: int | None = None,
        output_path: str | Path | None = None,
    ) -> tuple[np.ndarray, int, int]:
        """Synthesize Japanese speech from `text` and a `VoiceCode`."""
        if self.codec is None:
            raise RuntimeError("Codec is not loaded. Initialize PaletteEngine with load_codec=True.")
        toks = voice.tokens_coarse if use_coarse else voice.tokens_full
        wav, sr, frames = synthesize_from_tokens(
            self.teacher,
            self.tokenizer,
            self.codec,
            toks.to(self.device),
            text,
            seed=seed,
            steps=steps,
            cfg_scale=cfg_scale,
            max_seconds=max_seconds,
            fixed_frames=fixed_frames,
        )
        if output_path is not None:
            save_wav(Path(output_path), wav, sr)
        return wav, sr, frames
