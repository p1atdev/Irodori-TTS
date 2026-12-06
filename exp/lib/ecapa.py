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


def score_synthesis_eval(
    eval_json: Path,
    *,
    tmp_dir: Path,
    out_json: Path | None = None,
    extra_gallery_json: Path | None = None,
) -> dict:
    """Score synthesized audio against GT speaker embeddings & optional expanded gallery.

    If `extra_gallery_json` is provided (mapping `{character: [wav_path, ...]}`),
    Top-1 / Top-5 retrieval is computed against the full gallery (e.g. all 116 validation chars)
    instead of only the synthesized subset.
    """
    data = json.loads(eval_json.read_text())
    scorer = EcapaScorer(tmp_dir=tmp_dir, device="cpu")
    cond_names = list(data["mean_scores"].keys())
    dense_key = next((k for k in ("dense_wc_128d", "dense_wc_400step", "dense_wc") if k in cond_names), None)

    agg_real: dict[str, list[float]] = {c: [] for c in cond_names}
    agg_dense: dict[str, list[float]] = {c: [] for c in cond_names}
    per_case = []

    # Build GT gallery (case characters first, plus any extra distractor gallery characters)
    gallery_chars: list[str] = []
    gallery_vecs: list[torch.Tensor] = []
    char_to_gidx: dict[str, int] = {}

    for case in data["cases"]:
        char = case["character"]
        gt_paths = [Path(p) for p in case.get("gt_wavs", [case["gt_wav"]])]
        char_to_gidx[char] = len(gallery_chars)
        gallery_chars.append(char)
        gallery_vecs.append(scorer.embed_files_mean(gt_paths))

    if extra_gallery_json is not None and extra_gallery_json.exists():
        extra_map = json.loads(extra_gallery_json.read_text())
        for char, paths in sorted(extra_map.items()):
            if char in char_to_gidx:
                continue
            char_to_gidx[char] = len(gallery_chars)
            gallery_chars.append(char)
            gallery_vecs.append(scorer.embed_files_mean([Path(p) for p in paths]))

    gallery_mat = torch.stack(gallery_vecs, dim=0)  # (G, D)
    top1_hits: dict[str, int] = {c: 0 for c in cond_names}
    top5_hits: dict[str, int] = {c: 0 for c in cond_names}
    top10_hits: dict[str, int] = {c: 0 for c in cond_names}
    agg_ranks: dict[str, list[int]] = {c: [] for c in cond_names}
    agg_zmarg: dict[str, list[float]] = {c: [] for c in cond_names}

    for case in data["cases"]:
        g_idx = char_to_gidx[case["character"]]
        dense_emb = (
            scorer.embed_file(Path(case["conditions"][dense_key]["wav"])) if dense_key is not None else None
        )
        scores = {}
        for cond in cond_names:
            emb = scorer.embed_file(Path(case["conditions"][cond]["wav"]))
            sims = gallery_mat @ emb
            c_real = float(sims[g_idx].item())
            rank = int((sims > c_real).sum().item()) + 1
            dist_mask = torch.ones(sims.shape[0], dtype=torch.bool)
            dist_mask[g_idx] = False
            dist_sims = sims[dist_mask]
            if dist_sims.numel() >= 2:
                dist_mu = float(dist_sims.mean().item())
                dist_sd = max(float(dist_sims.std(unbiased=False).item()), 1e-6)
                z_margin: float | None = (c_real - dist_mu) / dist_sd
                agg_zmarg[cond].append(z_margin)
            else:
                z_margin = None
            if rank == 1:
                top1_hits[cond] += 1
            if rank <= 5:
                top5_hits[cond] += 1
            if rank <= 10:
                top10_hits[cond] += 1
            agg_real[cond].append(c_real)
            agg_ranks[cond].append(rank)
            entry = {
                "ecapa_to_real": round(c_real, 4),
                "retrieval_rank": rank,
                "z_margin": round(z_margin, 4) if z_margin is not None else None,
            }
            if dense_emb is not None:
                c_dense = float(torch.dot(emb, dense_emb).item())
                agg_dense[cond].append(c_dense)
                entry["ecapa_to_dense"] = round(c_dense, 4)
            scores[cond] = entry
        per_case.append({"character": case["character"], "slug": case["slug"], "scores": scores})

    n = len(data["cases"])
    mean_ecapa = {}
    for cond in cond_names:
        s_real = sorted(agg_real[cond])
        s_rank = sorted(agg_ranks[cond])
        med_real = s_real[n // 2] if n % 2 == 1 else 0.5 * (s_real[n // 2 - 1] + s_real[n // 2])
        med_rank = s_rank[n // 2] if n % 2 == 1 else 0.5 * (s_rank[n // 2 - 1] + s_rank[n // 2])
        zm_vals = agg_zmarg[cond]
        summary_row = {
            "ecapa_to_real": round(sum(agg_real[cond]) / n, 4),
            "ecapa_median": round(med_real, 4),
            "top1_accuracy": round(top1_hits[cond] / n, 4),
            "top5_accuracy": round(top5_hits[cond] / n, 4),
            "top10_accuracy": round(top10_hits[cond] / n, 4),
            "median_rank": round(med_rank, 1),
            "mean_z_margin": round(sum(zm_vals) / len(zm_vals), 4) if zm_vals else None,
        }
        if dense_key is not None:
            summary_row["ecapa_to_dense"] = round(sum(agg_dense[cond]) / n, 4)
        mean_ecapa[cond] = summary_row

    report = {
        "evaluated_characters": n,
        "gallery_size": len(gallery_chars),
        "dense_reference": dense_key,
        "mean_ecapa": mean_ecapa,
        "cases": per_case,
    }
    if out_json is not None:
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def score_steering_identity(steering_json: Path, *, tmp_dir: Path, out_json: Path | None = None) -> dict:
    """Measure speaker-identity preservation (ECAPA cosine vs alpha=0 base) across steered sweeps."""
    data = json.loads(steering_json.read_text())
    scorer = EcapaScorer(tmp_dir=tmp_dir, device="cpu")
    summary = {}
    for sys_name, sys_data in data["systems"].items():
        summary[sys_name] = {}
        for axis_name, axis_data in sys_data["axes"].items():
            cos_by_alpha: dict[str, list[float]] = {}
            for case in axis_data["cases"]:
                # Group renders by (text_idx, seed) so cosine compares identical text+seed to alpha=0
                by_key: dict[tuple[int, int], dict[float, Path]] = {}
                for render in case["renders"]:
                    key = (render["text_idx"], render["seed"])
                    by_key.setdefault(key, {})[float(render["alpha"])] = Path(render["wav"])
                for key, alpha_map in by_key.items():
                    if 0.0 not in alpha_map:
                        continue
                    base_emb = scorer.embed_file(alpha_map[0.0])
                    for alpha, wav_path in alpha_map.items():
                        cos = 1.0 if alpha == 0.0 else float(torch.dot(scorer.embed_file(wav_path), base_emb).item())
                        cos_by_alpha.setdefault(f"{alpha:+.1f}", []).append(cos)
            summary[sys_name][axis_name] = {
                a: round(sum(vals) / len(vals), 4) for a, vals in sorted(cos_by_alpha.items(), key=lambda x: float(x[0]))
            }
    if out_json is not None:
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-json", type=Path)
    parser.add_argument("--steering-json", type=Path)
    parser.add_argument("--extra-gallery-json", type=Path)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--tmp-dir", type=Path, default=Path("exp/tmp/ecapa"))
    args = parser.parse_args()
    if args.steering_json is not None:
        report = score_steering_identity(args.steering_json, tmp_dir=args.tmp_dir, out_json=args.out_json)
    elif args.eval_json is not None:
        report = score_synthesis_eval(
            args.eval_json,
            tmp_dir=args.tmp_dir,
            out_json=args.out_json,
            extra_gallery_json=args.extra_gallery_json,
        )
    else:
        raise ValueError("Provide --eval-json or --steering-json")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
