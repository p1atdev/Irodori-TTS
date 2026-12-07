"""Generate speech using a trained Resampler, optionally with SAE feature edits."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from irodori_tts.palette_io import configure_cache, file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--resampler", type=Path, required=True)
    parser.add_argument("--sae", type=Path)
    parser.add_argument(
        "--feature",
        action="append",
        default=[],
        help="Set a nonnegative SAE activation, e.g. 42=3.5; repeatable",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-root")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--max-seconds", type=float, default=20)
    args = parser.parse_args()
    if args.steps < 1 or args.max_seconds < 2 or args.output.suffix.lower() != ".wav":
        parser.error("Use positive --steps, --max-seconds >= 2, and a .wav output")
    root = configure_cache(args.cache_root)
    import soundfile as sf
    import torch

    from irodori_tts.codec import DACVAECodec, unpatchify_latent
    from irodori_tts.palette import PaletteAdapter
    from irodori_tts.palette_runtime import (
        duration_log_frames,
        encode_reference,
        encode_text,
        ensure_models,
        load_adapter,
        load_base,
    )
    from irodori_tts.rf import sample_euler_rf_cfg

    assets = ensure_models(root)
    resampler, info = load_adapter(args.resampler, "resampler", args.device)
    if info["base_sha256"] != assets["base"]["sha256"]:
        raise ValueError("Resampler belongs to a different base checkpoint")
    sae = None
    if args.sae:
        sae, sae_info = load_adapter(args.sae, "sae", args.device)
        if sae_info["data_identity"]["resampler_sha256"] != file_sha256(args.resampler):
            raise ValueError("SAE was trained with a different Resampler checkpoint")
    adapter = PaletteAdapter(resampler, sae).eval()
    edits = {}
    for expression in args.feature:
        index, value = expression.split("=", 1)
        if not math.isfinite(float(value)):
            raise ValueError("Feature values must be finite")
        edits[int(index)] = float(value)
    model, tokenizer = load_base(assets["base"]["path"], args.device, args.precision)
    codec = DACVAECodec.load(assets["codec"]["path"], device=args.device, dtype=torch.float32)
    wave, sr = sf.read(args.reference, dtype="float32", always_2d=True)
    if not 1 <= len(wave) / sr <= 120:
        raise ValueError("Use a reference between 1 and 120 seconds")
    with torch.no_grad():
        latent = codec.encode_waveform(torch.from_numpy(wave.T.copy()), sr)
        state = encode_reference(model, latent)
        mask = torch.ones(state.shape[:2], dtype=torch.bool, device=args.device)
        speaker, speaker_mask = adapter(state.float(), mask, edits)
        speaker = speaker.to(model.dtype)
        ids, text_mask, text_state, duration_features = encode_text(model, tokenizer, args.text)
        duration = duration_log_frames(
            model, text_state, text_mask, speaker, speaker_mask, duration_features
        )
        rate = codec.sample_rate / codec.model.hop_length
        frames = max(
            math.ceil(2 * rate),
            min(math.floor(args.max_seconds * rate), round(torch.expm1(duration).item())),
        )
        empty = torch.zeros(1, 1, device=args.device, dtype=torch.long)
        z = sample_euler_rf_cfg(
            model,
            ids,
            text_mask,
            None,
            None,
            math.ceil(frames / model.cfg.latent_patch_size),
            caption_input_ids=empty,
            caption_mask=empty.bool(),
            speaker_state_override=speaker,
            speaker_mask_override=speaker_mask,
            num_steps=args.steps,
            cfg_scale=3,
            cfg_guidance_mode="joint",
            seed=args.seed,
        )
        audio = codec.decode_latent(
            unpatchify_latent(z, model.cfg.latent_patch_size, model.cfg.latent_dim).float()
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not torch.isfinite(audio).all():
        raise ValueError("Generated waveform contains non-finite values")
    sf.write(args.output, audio[0, 0].float().cpu().numpy(), codec.sample_rate, subtype="FLOAT")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
