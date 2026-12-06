"""Offline SpeechBrain ECAPA-TDNN speaker embedding & similarity helper.

Run via:
    UV_CACHE_DIR="$PWD/.cache/uv" uv run --offline --with speechbrain python -m exp.lib.ecapa ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from torch.nn import functional as F

DEFAULT_ECAPA_DIR = Path(
    "/media/plat/WDC20/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
)


class EcapaScorer:
    def __init__(self, model_dir: Path = DEFAULT_ECAPA_DIR, *, tmp_dir: Path, device: str = "cpu"):
        from speechbrain.inference.classifiers import EncoderClassifier

        tmp_dir.mkdir(parents=True, exist_ok=True)
        self.model = EncoderClassifier.from_hparams(
            source=str(model_dir),
            savedir=str(tmp_dir),
            overrides={"pretrained_path": str(model_dir)},
            run_opts={"device": device},
        ).eval()

    @torch.inference_mode()
    def embed_file(self, path: Path) -> torch.Tensor:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = torch.from_numpy(wav.mean(axis=1))
        if sr != 16000:
            mono = torchaudio.functional.resample(mono, sr, 16000)
        if mono.numel() < 4000 or not torch.isfinite(mono).all():
            raise ValueError(f"Invalid waveform for ECAPA: {path}")
        emb = self.model.encode_batch(mono[None]).flatten().float()
        return F.normalize(emb, dim=0)

    @torch.inference_mode()
    def embed_files_mean(self, paths: list[Path]) -> torch.Tensor:
        vecs = [self.embed_file(p) for p in paths]
        return F.normalize(torch.stack(vecs, dim=0).mean(dim=0), dim=0)

    def cosine(self, path_a: Path, path_b: Path) -> float:
        return float(torch.dot(self.embed_file(path_a), self.embed_file(path_b)).item())


def score_synthesis_eval(eval_json: Path, *, tmp_dir: Path, out_json: Path | None = None) -> dict:
    data = json.loads(eval_json.read_text())
    scorer = EcapaScorer(tmp_dir=tmp_dir, device="cpu")
    cond_names = list(data["mean_scores"].keys())
    agg_real: dict[str, list[float]] = {c: [] for c in cond_names}
    agg_dense: dict[str, list[float]] = {c: [] for c in cond_names}
    per_case = []

    # Precompute GT gallery embeddings (multi-clip mean if gt_wavs is provided)
    gt_gallery = []
    for case in data["cases"]:
        gt_paths = [Path(p) for p in case.get("gt_wavs", [case["gt_wav"]])]
        gt_gallery.append(scorer.embed_files_mean(gt_paths))
    gallery_mat = torch.stack(gt_gallery, dim=0)  # (N, D)
    top1_hits: dict[str, int] = {c: 0 for c in cond_names}

    for i, case in enumerate(data["cases"]):
        gt_emb = gt_gallery[i]
        dense_key = "dense_wc_128d" if "dense_wc_128d" in case["conditions"] else cond_names[0]
        dense_emb = scorer.embed_file(Path(case["conditions"][dense_key]["wav"]))
        scores = {}
        for cond in cond_names:
            emb = scorer.embed_file(Path(case["conditions"][cond]["wav"]))
            sims = gallery_mat @ emb
            c_real = float(sims[i].item())
            rank = int((sims > c_real).sum().item()) + 1
            if rank == 1:
                top1_hits[cond] += 1
            c_dense = float(torch.dot(emb, dense_emb).item())
            agg_real[cond].append(c_real)
            agg_dense[cond].append(c_dense)
            scores[cond] = {
                "ecapa_to_real": round(c_real, 4),
                "ecapa_to_dense": round(c_dense, 4),
                "retrieval_rank": rank,
            }
        per_case.append({"character": case["character"], "slug": case["slug"], "scores": scores})

    n = len(data["cases"])
    report = {
        "gallery_size": n,
        "mean_ecapa": {
            cond: {
                "ecapa_to_real": round(sum(agg_real[cond]) / n, 4),
                "ecapa_to_dense": round(sum(agg_dense[cond]) / n, 4),
                "top1_accuracy": round(top1_hits[cond] / n, 4),
            }
            for cond in cond_names
        },
        "cases": per_case,
    }
    if out_json is not None:
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--tmp-dir", type=Path, default=Path("exp/tmp/ecapa"))
    args = parser.parse_args()
    report = score_synthesis_eval(args.eval_json, tmp_dir=args.tmp_dir, out_json=args.out_json)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
