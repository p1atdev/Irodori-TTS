#!/usr/bin/env python3
"""Standalone sref inference CLI for Irodori-TTS-v4.1-Small + exp/003 bottleneck & priors."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from irodori_tts.inference_runtime import save_wav

from exp.lib.paths import OUTPUTS_ROOT
from exp.lib.tts import load_tts_runtime, synthesize_with_info
from model_sref import CanonicalSpeakerBottleneck
from prior_sref import BaseSrefPrior, F0BalancedFlowPrior, F0BalancedGMMPrior

OUT_DIR = OUTPUTS_ROOT / "003_refined_bottleneck_and_knn_mixup_flow"
DEFAULT_DECODER_ONLY_CKPT = OUT_DIR / "stage1" / "decoder_only.pt"
DEFAULT_STAGE1_CKPT = OUT_DIR / "stage1" / "decoder_and_codes.pt"
DEFAULT_PRIORS_DIR = OUT_DIR / "priors"

PRIOR_FILE_MAP: dict[str, tuple[str, str]] = {
    "knn_mixup_flow": ("P3c_knn_mixup_flow.pt", "flow"),
    "flow_smooth050": ("P3b_flow_smooth050.pt", "flow"),
    "flow_smooth020": ("P3a_flow_smooth020.pt", "flow"),
    "gmm": ("P2_gmm.npz", "gmm"),
}


def parse_blend_spec(spec: str) -> list[tuple[int, float]]:
    """Parse '--blend 256:0.5,4096:0.5' into [(256, 0.5), (4096, 0.5)]."""
    text = str(spec).strip()
    if not text:
        raise ValueError("--blend spec must be non-empty.")
    items: list[tuple[int, float]] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            seed_str, w_str = part.split(":", 1)
            seed = int(seed_str.strip())
            weight = float(w_str.strip())
        else:
            seed = int(part)
            weight = 1.0
        items.append((seed, weight))
    if not items:
        raise ValueError(f"Could not parse any seed:weight pairs from {spec!r}")
    if abs(sum(w for _, w in items)) <= 1e-12:
        raise ValueError("Sum of --blend weights must be non-zero.")
    return items


def load_prior_by_name(
    prior_name: str,
    *,
    priors_dir: Path = DEFAULT_PRIORS_DIR,
    prior_path: Path | None = None,
    device: str | torch.device = "cpu",
) -> BaseSrefPrior:
    if prior_path is not None:
        p = Path(prior_path)
        if p.suffix == ".npz":
            return F0BalancedGMMPrior.load(p)
        return F0BalancedFlowPrior.load(p, device=device)

    if prior_name not in PRIOR_FILE_MAP:
        raise ValueError(f"Unknown prior {prior_name!r}. Choose from {sorted(PRIOR_FILE_MAP)}")
    filename, kind = PRIOR_FILE_MAP[prior_name]
    path = Path(priors_dir) / filename
    if not path.is_file():
        raise FileNotFoundError(f"Prior file not found: {path}")
    if kind == "gmm":
        return F0BalancedGMMPrior.load(path)
    return F0BalancedFlowPrior.load(path, device=device)


def resolve_decoder_ckpt(decoder_ckpt: Path | None) -> Path:
    if decoder_ckpt is not None:
        return Path(decoder_ckpt)
    if DEFAULT_DECODER_ONLY_CKPT.is_file():
        return DEFAULT_DECODER_ONLY_CKPT
    return DEFAULT_STAGE1_CKPT


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Synthesize Japanese speech from a deterministic sref seed or seed blend."
    )
    seed_grp = parser.add_mutually_exclusive_group(required=True)
    seed_grp.add_argument("--sref-seed", type=int, default=None, help="Integer speaker-reference seed.")
    seed_grp.add_argument(
        "--blend",
        type=str,
        default=None,
        help="Comma-separated seed:weight pairs, e.g. '256:0.5,4096:0.5'.",
    )
    parser.add_argument("--text", type=str, required=True, help="Target Japanese text to synthesize.")
    parser.add_argument("--caption", type=str, default="", help="Optional style/emotion caption.")
    parser.add_argument(
        "--prior",
        type=str,
        default="gmm",
        choices=sorted(PRIOR_FILE_MAP.keys()),
        help="Stage 2 prior name (default: gmm, Pareto-best in exp/003).",
    )
    parser.add_argument("--prior-path", type=Path, default=None, help="Optional explicit prior checkpoint path.")
    parser.add_argument("--priors-dir", type=Path, default=DEFAULT_PRIORS_DIR)
    parser.add_argument("--decoder-ckpt", type=Path, default=None)
    parser.add_argument("--temperature", type=float, default=1.0, help="Prior sampling temperature.")
    parser.add_argument("--output-wav", type=Path, required=True, help="Output 48kHz WAV path.")
    parser.add_argument("--gen-seed", type=int, default=42, help="Diffusion noise seed.")
    parser.add_argument("--num-steps", type=int, default=32)
    parser.add_argument("--cfg-scale-text", type=float, default=3.0)
    parser.add_argument("--cfg-scale-speaker", type=float, default=5.0)
    parser.add_argument(
        "--cfg-scale-caption",
        type=float,
        default=None,
        help="Caption CFG scale (default: 3.0 if --caption is non-empty, else 0.0).",
    )
    parser.add_argument("--duration-scale", type=float, default=1.0)
    parser.add_argument("--max-seconds", type=float, default=15.0)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    decoder_path = resolve_decoder_ckpt(args.decoder_ckpt)
    bottleneck, _, _ = CanonicalSpeakerBottleneck.load_checkpoint(decoder_path, device=args.device)
    bottleneck.eval()
    prior = load_prior_by_name(
        args.prior,
        priors_dir=args.priors_dir,
        prior_path=args.prior_path,
        device=args.device,
    )

    if args.sref_seed is not None:
        speaker_tokens = prior.generate(
            args.sref_seed,
            bottleneck,
            device=args.device,
            temperature=args.temperature,
        )
        sref_desc = f"seed={args.sref_seed}"
    else:
        blend_items = parse_blend_spec(args.blend)
        speaker_tokens = prior.blend(
            blend_items,
            bottleneck,
            device=args.device,
            temperature=args.temperature,
        )
        sref_desc = f"blend={blend_items}"

    cap_str = "" if args.caption is None else str(args.caption).strip()
    cfg_cap = args.cfg_scale_caption if args.cfg_scale_caption is not None else (3.0 if cap_str else 0.0)

    runtime = load_tts_runtime(device=args.device)
    audio, info = synthesize_with_info(
        runtime.model,
        runtime.tokenizer,
        runtime.codec,
        speaker_tokens.to(device=runtime.device, dtype=runtime.model.dtype),
        args.text,
        caption=cap_str,
        caption_tokenizer=runtime.caption_tokenizer,
        seed=args.gen_seed,
        num_steps=args.num_steps,
        cfg_scale_text=args.cfg_scale_text,
        cfg_scale_speaker=args.cfg_scale_speaker,
        cfg_scale_caption=cfg_cap,
        cfg_guidance_mode="independent",
        duration_scale=args.duration_scale,
        max_seconds=args.max_seconds,
    )
    args.output_wav.parent.mkdir(parents=True, exist_ok=True)
    save_wav(args.output_wav, audio, runtime.codec.sample_rate)
    dur_sec = round(float(audio.shape[-1]) / float(runtime.codec.sample_rate), 3)
    print(
        json.dumps(
            {
                "output_wav": str(args.output_wav),
                "prior": args.prior,
                "temperature": args.temperature,
                "sref": sref_desc,
                "caption": cap_str,
                "cfg_scale_caption": cfg_cap,
                "duration_sec": dur_sec,
                "sample_rate": runtime.codec.sample_rate,
                "decoder_ckpt": str(decoder_path),
                "info": info,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
