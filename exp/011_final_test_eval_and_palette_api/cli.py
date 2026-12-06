"""Clean CLI for Irodori-TTS-Palette: transcript-free voice encoding, 4-axis steering & synthesis.

Examples:
  # 1. One-shot clone + steer + synthesize from 1 or more reference clips:
  python -m exp.011_final_test_eval_and_palette_api.cli clone \
    --ref path/to/ref.wav --mode refined \
    --text "今日はよく晴れていますね。" \
    --pitch +1.0 --brightness +0.5 --breathiness 0.0 --expressiveness +0.5 \
    --out out.wav --save-code voice.safetensors

  # 2. Encode reference audio to a reusable editable voice code (.safetensors):
  python -m exp.011_final_test_eval_and_palette_api.cli encode \
    --ref ref1.wav ref2.wav --mode fast --out voice.safetensors

  # 3. Steer & synthesize from a saved voice code:
  python -m exp.011_final_test_eval_and_palette_api.cli synthesize \
    --code voice.safetensors --text "一緒に旅に出ましょう。" \
    --pitch -1.0 --breathiness +1.5 --out out_steered.wav
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from exp.lib.palette_api import (
    DEFAULT_CONCEPT_STATS,
    DEFAULT_DICTIONARY_CKPT,
    DEFAULT_ENCODER_CKPT,
    DEFAULT_ENCODER_CONFIG,
    PaletteEngine,
    VoiceCode,
)


def _add_engine_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dictionary-ckpt", type=Path, default=DEFAULT_DICTIONARY_CKPT)
    parser.add_argument("--encoder-ckpt", type=Path, default=DEFAULT_ENCODER_CKPT)
    parser.add_argument("--encoder-config", type=Path, default=DEFAULT_ENCODER_CONFIG)
    parser.add_argument("--concept-stats", type=Path, default=DEFAULT_CONCEPT_STATS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        choices=("bf16", "fp32"),
        help="Default: bf16 on CUDA, fp32 on CPU",
    )


def _add_steering_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pitch", type=float, default=0.0, help="Pitch slider alpha (~[-2.0, +2.0])")
    parser.add_argument("--brightness", type=float, default=0.0, help="Brightness slider alpha (~[-2.0, +2.0])")
    parser.add_argument("--breathiness", type=float, default=0.0, help="Breathiness slider alpha (~[-2.0, +2.0])")
    parser.add_argument("--expressiveness", type=float, default=0.0, help="Expressiveness slider alpha (~[-2.0, +2.0])")


def _add_synth_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--text", type=str, required=True, help="Japanese text to synthesize")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--cfg-scale", type=float, default=3.0)
    parser.add_argument("--max-seconds", type=float, default=12.0)
    parser.add_argument("--coarse-only", action="store_true", help="Synthesize using only Macro k=8 tokens")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Irodori-TTS-Palette CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # encode
    p_enc = sub.add_parser("encode", help="Encode 1+ reference WAV/FLAC files into an editable VoiceCode")
    p_enc.add_argument("--ref", type=Path, nargs="+", required=True, help="Reference audio file(s)")
    p_enc.add_argument("--mode", type=str, default="fast", choices=("fast", "refined"))
    p_enc.add_argument("--ttr-steps", type=int, default=None)
    p_enc.add_argument("--out", type=Path, required=True, help="Output .safetensors voice code path")
    _add_engine_args(p_enc)

    # synthesize
    p_syn = sub.add_parser("synthesize", help="Steer & synthesize speech from a saved VoiceCode")
    p_syn.add_argument("--code", type=Path, required=True, help="Saved .safetensors voice code")
    p_syn.add_argument("--out", type=Path, required=True, help="Output WAV path")
    _add_steering_args(p_syn)
    _add_synth_args(p_syn)
    _add_engine_args(p_syn)

    # clone (one-shot encode + steer + synthesize)
    p_clone = sub.add_parser("clone", help="One-shot reference encode + 4-axis steering + synthesis")
    p_clone.add_argument("--ref", type=Path, nargs="+", required=True, help="Reference audio file(s)")
    p_clone.add_argument("--mode", type=str, default="fast", choices=("fast", "refined"))
    p_clone.add_argument("--ttr-steps", type=int, default=None)
    p_clone.add_argument(
        "--save-code",
        type=Path,
        default=None,
        help="Optional .safetensors output for the base (unsteered) VoiceCode for reuse",
    )
    p_clone.add_argument("--out", type=Path, required=True, help="Output WAV path")
    _add_steering_args(p_clone)
    _add_synth_args(p_clone)
    _add_engine_args(p_clone)

    args = parser.parse_args(argv)
    precision = args.precision or ("fp32" if args.device == "cpu" else "bf16")
    engine = PaletteEngine.from_checkpoints(
        dictionary_ckpt=args.dictionary_ckpt,
        encoder_ckpt=args.encoder_ckpt,
        encoder_config=args.encoder_config,
        concept_stats=args.concept_stats,
        device=args.device,
        precision=precision,
        load_codec=True,
    )

    if args.command == "encode":
        vc = engine.encode_wavs(args.ref, mode=args.mode, ttr_steps=args.ttr_steps)
        out = vc.save(args.out)
        print(
            json.dumps(
                {
                    "saved_code": str(out),
                    "mode": vc.mode,
                    "num_clips": vc.num_clips,
                    "elapsed_ms": vc.elapsed_ms,
                    "bipolar_values": vc.bipolar_values,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "synthesize":
        vc = VoiceCode.load(args.code, device=args.device)
        vc_s = engine.steer(
            vc,
            pitch=args.pitch,
            brightness=args.brightness,
            breathiness=args.breathiness,
            expressiveness=args.expressiveness,
        )
        wav, sr, frames = engine.synthesize(
            args.text,
            vc_s,
            seed=args.seed,
            steps=args.steps,
            cfg_scale=args.cfg_scale,
            max_seconds=args.max_seconds,
            use_coarse=args.coarse_only,
            output_path=args.out,
        )
        print(
            json.dumps(
                {
                    "saved_wav": str(args.out),
                    "duration_s": round(len(wav) / sr, 2),
                    "frames": frames,
                    "steering": vc_s.steering,
                    "bipolar_values": vc_s.bipolar_values,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "clone":
        vc = engine.encode_wavs(args.ref, mode=args.mode, ttr_steps=args.ttr_steps)
        if args.save_code is not None:
            vc.save(args.save_code)
        vc_s = engine.steer(
            vc,
            pitch=args.pitch,
            brightness=args.brightness,
            breathiness=args.breathiness,
            expressiveness=args.expressiveness,
        )
        wav, sr, frames = engine.synthesize(
            args.text,
            vc_s,
            seed=args.seed,
            steps=args.steps,
            cfg_scale=args.cfg_scale,
            max_seconds=args.max_seconds,
            use_coarse=args.coarse_only,
            output_path=args.out,
        )
        print(
            json.dumps(
                {
                    "saved_wav": str(args.out),
                    "saved_code": str(args.save_code) if args.save_code else None,
                    "saved_code_steered": False if args.save_code else None,
                    "mode": vc.mode,
                    "encode_ms": vc.elapsed_ms,
                    "duration_s": round(len(wav) / sr, 2),
                    "frames": frames,
                    "steering": vc_s.steering,
                    "bipolar_values": vc_s.bipolar_values,
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
