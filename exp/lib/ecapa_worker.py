"""Subprocess worker for offline SpeechBrain ECAPA-TDNN speaker embeddings.

Run via:
    UV_CACHE_DIR=".../Irodori-TTS-Palette/.cache/uv" \
    uv run --offline --with speechbrain python -m exp.lib.ecapa_worker \
      --input-json paths.json --output-npz embeddings.npz --tmp-dir /tmp/ecapa_cache
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.nn import functional as F

DEFAULT_ECAPA_DIR = Path(
    "/media/plat/WDC20/huggingface/hub/"
    "models--speechbrain--spkrec-ecapa-voxceleb/snapshots/"
    "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument("--output-npz", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_ECAPA_DIR)
    parser.add_argument("--tmp-dir", type=Path, default=Path("/tmp/ecapa_tmp"))
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    from speechbrain.inference.classifiers import EncoderClassifier

    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    model = EncoderClassifier.from_hparams(
        source=str(args.model_dir),
        savedir=str(args.tmp_dir),
        overrides={"pretrained_path": str(args.model_dir)},
        run_opts={"device": args.device},
    ).eval()

    paths = json.loads(args.input_json.read_text())
    embs = np.zeros((len(paths), 192), dtype=np.float32)
    valid = np.zeros((len(paths),), dtype=bool)
    errors: list[str] = []

    with torch.inference_mode():
        for idx, p_str in enumerate(paths):
            try:
                wav, sr = sf.read(p_str, dtype="float32", always_2d=True)
                mono = torch.from_numpy(wav.mean(axis=1))
                if sr != 16000:
                    mono = torchaudio.functional.resample(mono, sr, 16000)
                if mono.numel() < 1600 or not torch.isfinite(mono).all():
                    raise ValueError(f"too short or non-finite ({mono.numel()} samples)")
                emb = model.encode_batch(mono[None].to(args.device)).flatten().float().cpu()
                emb = F.normalize(emb, dim=0)
                if not torch.isfinite(emb).all():
                    raise ValueError("non-finite ECAPA embedding")
                embs[idx] = emb.numpy()
                valid[idx] = True
            except Exception as exc:
                errors.append(f"{p_str}: {exc}")

    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output_npz,
        embeddings=embs,
        valid=valid,
        paths=np.array(paths, dtype=object),
        errors=np.array(errors, dtype=object),
    )


if __name__ == "__main__":
    main()
