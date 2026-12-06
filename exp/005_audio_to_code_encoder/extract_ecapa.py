"""Extract offline ECAPA-TDNN 192D embeddings for exp/005 utterance manifest."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from exp.lib.ecapa import EcapaScorer
from exp.lib.io import DEFAULT_DATASET_ROOT

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    manifest = json.loads((ARTIFACTS / "clip_manifest.json").read_text())
    scorer = EcapaScorer(tmp_dir=Path("exp/tmp/ecapa"), device="cpu")

    out = {}
    for split in ("joint", "transfer"):
        rows = manifest[split]
        embs = []
        for i, row in enumerate(rows):
            embs.append(scorer.embed_file(DEFAULT_DATASET_ROOT / row["audio_path"]))
            if (i + 1) % 200 == 0 or i + 1 == len(rows):
                print(f"[ECAPA {split}] {i + 1}/{len(rows)}", flush=True)
        out[split] = torch.stack(embs, dim=0).float()

    save_file(out, str(ARTIFACTS / "ecapa_embeddings.safetensors"))
    print("Saved ECAPA embeddings to", ARTIFACTS / "ecapa_embeddings.safetensors", flush=True)


if __name__ == "__main__":
    main()
