"""Fetch a bounded Japanese voice subset, split by character, and stage on SSD.

No source code from dataset repositories is executed. Parquet metadata is read
without audio columns first; only row groups containing selected clips are read.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from irodori_tts.palette_io import (
    atomic_json,
    configure_cache,
    file_sha256,
    fingerprint,
    read_jsonl,
    require_space,
    safe_relative,
    write_jsonl,
)

SOURCES = {
    "eroge_v2": (
        "NandemoGHS/Japanese-Eroge-Voice-V2",
        "7bb9eca20fdf029e70d2eed83c9b1803a0ed6555",
        520,
    ),
    "arknights": ("deepghs/arknights_voices_jp", "d534a29504354d9c5abddf7e8f60059b79922ffd", 0),
    "fgo": ("deepghs/fgo_voices_jp", "8fe1cbd07be28420b3cbf957dcfce74a4ff343f3", 0),
    "genshin": ("OpenSpeechHub/Genshin-Voice-Ja", "26c364cf83bcf9474051f058fa1ca4a97974bd36", 152),
}


def normalized_label(value) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def canonical_character(source: str, row: dict, rules: dict) -> tuple[str, str] | None:
    work = normalized_label(row.get("source_dataset")) if source == "eroge_v2" else source
    raw = normalized_label(row.get("speaker") if source == "genshin" else row.get("char_id"))
    if not raw or not work or raw in rules.get("exclude_labels", {}).get(source, []):
        return None
    label = raw
    if source == "fgo":
        # Exact Japanese name matches merge costume/card IDs, never voice actors.
        label = normalized_label(row.get("char_jpname")) or raw
    if source == "arknights":
        match = re.fullmatch(r"char_\d+_([a-z]+)\d*", raw)
        if match:
            label = match.group(1)
    label = rules.get("aliases", {}).get(source, {}).get(label, label)
    return f"{source}:{work}:{label}", work


def select_diverse(
    rows: list[dict], count: int, seed: int, max_per_character: int = 2
) -> list[dict]:
    """Round-robin works/characters; take all available first clips before seconds."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row["character_group"]].append(row)
    works = defaultdict(list)
    for key in sorted(groups):
        rng.shuffle(groups[key])
        works[groups[key][0]["work_id"]].append(key)
    work_keys = sorted(works)
    rng.shuffle(work_keys)
    for keys in works.values():
        rng.shuffle(keys)
    order = []
    while any(works.values()):
        for work in work_keys:
            if works[work]:
                order.append(works[work].pop())
    selected = []
    used_texts = defaultdict(set)
    for _ in range(max_per_character):
        for key in order:
            while groups[key]:
                row = groups[key].pop()
                text = normalized_label(row["transcript"])
                if text and text not in used_texts[key]:
                    selected.append(row)
                    used_texts[key].add(text)
                    break
            if len(selected) == count:
                return selected
    return selected


def split_characters(rows: list[dict], seed: int) -> list[dict]:
    for source in SOURCES:
        groups = sorted({r["character_group"] for r in rows if r["source"] == source})
        random.Random(f"{seed}:{source}").shuffle(groups)
        n_eval = max(1, round(len(groups) * 0.1))
        if len(groups) < 3:
            raise ValueError(f"Need at least three character groups for {source}")
        assignment = {
            g: "test" if i < n_eval else "validation" if i < 2 * n_eval else "train"
            for i, g in enumerate(groups)
        }
        for row in rows:
            if row["source"] == source:
                row["split"] = assignment[row["character_group"]]
    return rows


def decode_audio(blob: bytes, suffix: str):
    import numpy as np
    import soundfile as sf

    try:
        waveform, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        with tempfile.NamedTemporaryFile(suffix=suffix) as temp:
            temp.write(blob)
            temp.flush()
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    temp.name,
                    "-f",
                    "wav",
                    "-c:a",
                    "pcm_f32le",
                    "pipe:1",
                ],
                capture_output=True,
                check=True,
                timeout=30,
            )
        waveform, sr = sf.read(io.BytesIO(result.stdout), dtype="float32", always_2d=True)
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError("Empty or non-finite audio")
    return waveform, sr


def read_candidates(
    fs, source: str, shard_limit: int, rules: dict, metadata_dir: Path
) -> list[dict]:
    import pyarrow.parquet as pq

    repo, revision, shards = SOURCES[source]
    files = (
        [f"data/train-{i:05d}-of-{shards:05d}.parquet" for i in range(shard_limit)]
        if shards
        else ["table.parquet"]
    )
    result = []
    for name in files:
        local = metadata_dir / source / Path(name).name
        if local.exists():
            table = pq.read_table(local)
        else:
            with fs.open(
                f"datasets/{repo}@{revision}/{name}", "rb", block_size=64 * 1024
            ) as handle:
                parquet = pq.ParquetFile(handle)
                columns = [c for c in parquet.schema_arrow.names if c != "audio"]
                table = parquet.read(columns=columns)
                row_groups = [
                    i
                    for i in range(parquet.num_row_groups)
                    for _ in range(parquet.metadata.row_group(i).num_rows)
                ]
                import pyarrow as pa

                table = table.append_column("_row_group", pa.array(row_groups))
            local.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, local)
        for i, entry in enumerate(table.to_pylist()):
            identity = canonical_character(source, entry, rules)
            text = normalized_label(entry.get("text", entry.get("voice_text")))
            duration = entry.get("duration", entry.get("time"))
            if (
                identity is None
                or not text
                or (duration is not None and not 2 <= float(duration) <= 20)
            ):
                continue
            if source == "genshin" and entry.get("language") not in (None, "Japanese", "ja"):
                continue
            group, work = identity
            key = f"{name}:row={i}" if shards else str(entry["id"])
            result.append(
                {
                    "sample_id": source + "_" + hashlib.sha256(key.encode()).hexdigest()[:16],
                    "source": source,
                    "source_repo": repo,
                    "revision": revision,
                    "source_key": key,
                    "source_file": name,
                    "row_index": i,
                    "row_group": entry.pop("_row_group"),
                    "character_group": group,
                    "work_id": work,
                    "transcript": text,
                    "metadata": entry,
                }
            )
    print(
        json.dumps(
            {
                "source": source,
                "eligible_metadata_rows": len(result),
                "character_groups": len({r["character_group"] for r in result}),
            }
        ),
        flush=True,
    )
    return result


def fetch_selected(fs, source, candidates, target, output, seed, transfer_budget):
    import numpy as np
    import pyarrow.parquet as pq
    import requests
    import soundfile as sf

    selected = select_diverse(
        candidates, min(len(candidates), target + max(100, target // 2)), seed
    )
    existing = output / f"{source}.jsonl"
    saved = {r["source_key"]: r for r in read_jsonl(existing)} if existing.exists() else {}
    eligible_by_key = {r["source_key"]: r for r in candidates}
    excluded_file = output / f"{source}_excluded.json"
    excluded = json.loads(excluded_file.read_text()) if excluded_file.exists() else {}
    for key, row in list(saved.items()):
        if key not in eligible_by_key:
            del saved[key]
            continue
        row["character_group"] = eligible_by_key[key]["character_group"]
        row["work_id"] = eligible_by_key[key]["work_id"]
        peak = row.get("peak_abs")
        if peak is None:
            wave, _ = sf.read(output / row["audio_path"], dtype="float32")
            peak = float(np.abs(wave).max())
        row["peak_abs"] = peak
        if peak >= 0.999999:
            excluded[key] = "Full-scale/saturated audio excluded before training"
            del saved[key]
    atomic_json(excluded_file, excluded)
    pending = (
        [r for r in selected if r["source_key"] not in saved and r["source_key"] not in excluded]
        if len(select_diverse(list(saved.values()), target, seed)) < target
        else []
    )
    errors_file = output / f"{source}_errors.json"
    errors = json.loads(errors_file.read_text()) if errors_file.exists() else []
    byte_hashes = {r["pcm_sha256"] for r in saved.values()}

    def save(row, blob, suffix):
        waveform, sr = decode_audio(blob, suffix)
        duration = len(waveform) / sr
        if (
            not 2 <= duration <= 20
            or float(np.sqrt(np.mean(waveform.astype("float64") ** 2))) < 1e-5
        ):
            raise ValueError("Duration out of range or silent audio")
        peak = float(np.abs(waveform).max())
        if peak >= 0.999999:
            excluded[row["source_key"]] = (
                "Full-scale/saturated audio excluded before FLAC conversion"
            )
            raise ValueError(excluded[row["source_key"]])
        mono = waveform.mean(axis=1)
        pcm = hashlib.sha256(mono.astype("<f4").tobytes() + str(sr).encode()).hexdigest()
        if pcm in byte_hashes:
            raise ValueError("Duplicate decoded audio")
        # Lossless container for consistent loading; no trimming/denoising/gain changes.
        relative = f"audio/{row['sample_id']}.flac"
        path = output / relative
        path.parent.mkdir(exist_ok=True)
        sf.write(path, waveform, sr, subtype="PCM_24")
        row.update(
            audio_path=relative,
            sha256=file_sha256(path),
            original_sha256=hashlib.sha256(blob).hexdigest(),
            pcm_sha256=pcm,
            duration_seconds=duration,
            sample_rate=sr,
            channels=waveform.shape[1],
            peak_abs=peak,
            quality_status="decode_checked_not_individually_audited",
        )
        saved[row["source_key"]] = row
        byte_hashes.add(pcm)

    if SOURCES[source][2]:
        grouped = defaultdict(list)
        for row in pending:
            grouped[(row["source_file"], row["row_group"])].append(row)
        repo, rev, _ = SOURCES[source]
        for (name, rg), rows in grouped.items():
            with fs.open(f"datasets/{repo}@{rev}/{name}", "rb", block_size=1024**2) as handle:
                parquet = pq.ParquetFile(handle)
                size = sum(
                    parquet.metadata.row_group(rg).column(i).total_compressed_size
                    for i in range(parquet.metadata.num_columns)
                )
                transfer_budget[0] -= size
                if transfer_budget[0] < 0:
                    raise RuntimeError(
                        "Audio row-group transfer budget exhausted; rerun with a larger --max-transfer-gib"
                    )
                print(
                    json.dumps(
                        {
                            "source": source,
                            "file": name,
                            "row_group": rg,
                            "transfer_mib": round(size / 1024**2, 1),
                        }
                    ),
                    flush=True,
                )
                audio = parquet.read_row_group(rg, columns=["audio"]).column("audio").to_pylist()
                start = sum(parquet.metadata.row_group(i).num_rows for i in range(rg))
            for row in rows:
                entry = audio[row["row_index"] - start]
                try:
                    save(row, entry["bytes"], Path(entry.get("path") or "audio.wav").suffix)
                except (
                    ValueError,
                    RuntimeError,
                    sf.LibsndfileError,
                    subprocess.CalledProcessError,
                ) as exc:
                    errors.append({"sample_id": row["sample_id"], "error": str(exc)})
            write_jsonl(existing, list(saved.values()))
            del audio
    else:
        from concurrent.futures import ThreadPoolExecutor

        def fetch(row):
            try:
                with requests.get(
                    row["metadata"]["file_url"], stream=True, timeout=(15, 40)
                ) as response:
                    response.raise_for_status()
                    blob = bytearray()
                    for chunk in response.iter_content(256 * 1024):
                        blob.extend(chunk)
                        if len(blob) > 12 * 1024**2:
                            raise ValueError("Audio exceeds per-file bound")
                return row, bytes(blob), None
            except (requests.RequestException, ValueError) as exc:
                return row, None, type(exc).__name__

        with ThreadPoolExecutor(max_workers=5) as pool:
            for row, blob, error in pool.map(fetch, pending):
                try:
                    if error:
                        raise ValueError(error)
                    save(row, blob, Path(row["metadata"]["filename"]).suffix)
                except (ValueError, RuntimeError, sf.LibsndfileError) as exc:
                    errors.append({"sample_id": row["sample_id"], "error": str(exc)})
                if len(saved) % 25 == 0:
                    write_jsonl(existing, list(saved.values()))
                    print(
                        json.dumps({"source": source, "saved_candidates": len(saved)}), flush=True
                    )
    write_jsonl(existing, list(saved.values()))
    atomic_json(output / f"{source}_errors.json", errors)
    atomic_json(excluded_file, excluded)
    return select_diverse(list(saved.values()), target, seed)


def stage_dataset(manifest: Path, root: Path) -> Path:
    rows = read_jsonl(manifest)
    identity = fingerprint(rows)[:16]
    destination = root / "datasets" / identity
    required = sum(safe_relative(manifest.parent, r["audio_path"]).stat().st_size for r in rows)
    require_space(root, required)
    for row in rows:
        source = safe_relative(manifest.parent, row["audio_path"])
        target = safe_relative(destination, row["audio_path"])
        if not target.exists() or file_sha256(target) != row["sha256"]:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".tmp")
            shutil.copyfile(source, temporary)
            if file_sha256(temporary) != row["sha256"]:
                raise ValueError(f"Copy hash mismatch: {source}")
            temporary.replace(target)
    write_jsonl(destination / "manifest.jsonl", rows)
    atomic_json(
        root / "dataset.json",
        {
            "manifest": str(destination.relative_to(root) / "manifest.jsonl"),
            "fingerprint": fingerprint(rows),
            "clips": len(rows),
        },
    )
    return destination / "manifest.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/palette/dataset"))
    parser.add_argument("--cache-root")
    parser.add_argument("--characters", type=Path, default=Path("configs/palette_characters.json"))
    parser.add_argument("--game-clips", type=int, default=200)
    parser.add_argument(
        "--shards",
        type=int,
        default=2,
        help="Maximum first Parquet shards to inspect per embedded source",
    )
    parser.add_argument("--max-transfer-gib", type=float, default=4)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument(
        "--reselect",
        action="store_true",
        help="Reapply updated character/quality rules to retained candidates",
    )
    args = parser.parse_args()
    root = configure_cache(args.cache_root)
    output = args.output.resolve()
    if args.stage_only:
        print(stage_dataset(output / "manifest.jsonl", root))
        return
    if args.game_clips < 3 or not 1 <= args.shards <= 152:
        parser.error("--game-clips must be >=3 and --shards in [1,152]")
    require_space(root, 2 * 1024**3)
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    rules = json.loads(args.characters.read_text())
    output.mkdir(parents=True, exist_ok=True)
    settings = {
        "sources": SOURCES,
        "rules": rules,
        "seed": args.seed,
        "shards": args.shards,
        "game_clips": args.game_clips,
        "format": "flac_pcm24_v1",
        "maximum_peak_exclusive": 0.999999,
    }
    provenance = output / "selection_settings.json"
    if (
        provenance.exists()
        and json.loads(provenance.read_text()) != json.loads(json.dumps(settings))
        and not args.reselect
    ):
        raise ValueError("Selection settings changed; use a new --output directory")
    atomic_json(provenance, settings)
    chosen = []
    budget = [int(args.max_transfer_gib * 1024**3)]
    for source in SOURCES:
        candidates = read_candidates(fs, source, args.shards, rules, output / "metadata")
        if args.metadata_only:
            continue
        chosen.extend(
            fetch_selected(
                fs,
                source,
                candidates,
                args.game_clips * (3 if source == "eroge_v2" else 1),
                output,
                args.seed,
                budget,
            )
        )
    if args.metadata_only:
        return
    counts = Counter(r["source"] for r in chosen)
    if any(counts[s] != args.game_clips * (3 if s == "eroge_v2" else 1) for s in SOURCES):
        raise RuntimeError(
            f"Not enough eligible clips: {dict(counts)}. Candidate audio retained; increase --shards in a new output or lower --game-clips."
        )
    if len({r["pcm_sha256"] for r in chosen}) != len(chosen):
        raise ValueError(
            "Cross-source duplicate detected; curate candidate lists before finalizing"
        )
    split_characters(chosen, args.seed)
    write_jsonl(output / "manifest.jsonl", chosen)
    for split in ("train", "validation", "test"):
        write_jsonl(output / f"{split}.jsonl", [r for r in chosen if r["split"] == split])
    summary = {
        "clips": len(chosen),
        "sources": dict(counts),
        "splits": dict(Counter(r["split"] for r in chosen)),
        "characters": len({r["character_group"] for r in chosen}),
        "max_clips_per_character": max(Counter(r["character_group"] for r in chosen).values()),
        "hours": sum(r["duration_seconds"] for r in chosen) / 3600,
        "audio_bytes": sum((output / r["audio_path"]).stat().st_size for r in chosen),
        "quality_note": "Source quality was reviewed on previews. New clips pass decode/duration/silence checks, not ASR/perceptual quality review.",
        "selection_note": "Bounded first-shard metadata pool, balanced by work/character; not a globally random corpus sample.",
    }
    atomic_json(output / "summary.json", summary)
    destination = stage_dataset(output / "manifest.jsonl", root)
    print(json.dumps({**summary, "ssd_manifest": str(destination)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
