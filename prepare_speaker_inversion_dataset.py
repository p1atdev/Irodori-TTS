"""Prepare a resumable multi-utterance character dataset for Speaker Inversion.

All downloads, metadata, logs and temporary files live on HDD under --output.
Only final model-ready tensors are written to the SSD --cache-root.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import shutil
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from irodori_tts.palette_io import (
    atomic_json,
    file_sha256,
    fingerprint,
    read_jsonl,
    require_space,
    write_jsonl,
)
from irodori_tts.text_normalization import normalize_text
from prepare_palette_dataset import SOURCES, canonical_character, decode_audio, normalized_label


def append_records(path, records):
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def inventory(cfg, output, rules):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    jobs = []
    for source, (_, _, shards) in SOURCES.items():
        names = (
            [
                f"data/train-{i:05d}-of-{shards:05d}.parquet"
                for i in range(cfg["metadata_shards"][source])
            ]
            if shards
            else ["table.parquet"]
        )
        for name in names:
            local = output / "metadata" / source / Path(name).name
            local.parent.mkdir(parents=True, exist_ok=True)
            previous = Path("data/palette/dataset/metadata") / source / local.name
            if not local.exists() and previous.exists():
                shutil.copy2(previous, local)
            if not local.exists():
                jobs.append((source, name, local))

    def fetch(job):
        source, name, local = job
        repo, revision, _ = SOURCES[source]
        for attempt in range(4):
            try:
                fs = HfFileSystem()
                with fs.open(
                    f"datasets/{repo}@{revision}/{name}", "rb", block_size=64 * 1024
                ) as handle:
                    parquet = pq.ParquetFile(handle)
                    columns = [c for c in parquet.schema_arrow.names if c != "audio"]
                    table = parquet.read(columns=columns)
                    group_ids = [
                        i
                        for i in range(parquet.num_row_groups)
                        for _ in range(parquet.metadata.row_group(i).num_rows)
                    ]
                    table = table.append_column("_row_group", pa.array(group_ids))
                    table = table.append_column("_row_index", pa.array(range(table.num_rows)))
                temporary = local.with_suffix(".tmp")
                pq.write_table(table, temporary)
                temporary.replace(local)
                return source, name, table.num_rows
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), 1):
            source, name, count = future.result()
            if index % 8 == 0 or index == len(jobs):
                print(
                    json.dumps(
                        {
                            "stage": "metadata",
                            "done": index,
                            "total": len(jobs),
                            "last_source": source,
                            "last_file": name,
                            "rows": count,
                        }
                    ),
                    flush=True,
                )
    candidates = []
    metadata_hashes = {}
    for source in SOURCES:
        for path in sorted((output / "metadata" / source).glob("*.parquet")):
            metadata_hashes[str(path.relative_to(output))] = file_sha256(path)
            name = "data/" + path.name if SOURCES[source][2] else path.name
            for row_index, row in enumerate(pq.read_table(path).to_pylist()):
                identity = canonical_character(source, row, rules)
                text = normalize_text(normalized_label(row.get("text", row.get("voice_text"))))
                seconds = row.get("duration", row.get("time"))
                if (
                    identity is None
                    or not text
                    or (
                        seconds is not None
                        and not cfg["min_seconds"] <= float(seconds) <= cfg["max_seconds"]
                    )
                ):
                    continue
                if source == "genshin" and row.get("language") not in (None, "Japanese", "ja"):
                    continue
                group, work = identity
                key = f"{name}:row={row_index}" if SOURCES[source][2] else str(row["id"])
                caption = row.get("caption") or ""
                if source == "arknights" and row.get("voice_title"):
                    caption = f"場面：{row['voice_title']}。"
                candidates.append(
                    {
                        "sample_id": source + "_" + hashlib.sha256(key.encode()).hexdigest()[:16],
                        "source": source,
                        "source_repo": SOURCES[source][0],
                        "revision": SOURCES[source][1],
                        "source_key": key,
                        "source_file": name,
                        "row_index": row_index,
                        "row_group": row.pop("_row_group"),
                        "character_group": group,
                        "work_id": work,
                        "text": text,
                        "caption": caption,
                        "metadata": row,
                    }
                )
    write_jsonl(output / "candidates.jsonl", candidates)
    groups = group_candidates(candidates)
    summary = {}
    for source in SOURCES:
        counts = [len(rows) for group, rows in groups.items() if rows[0]["source"] == source]
        summary[source] = {
            "characters": len(counts),
            "unique_text_clips": sum(counts),
            "characters_at_least": {str(n): sum(c >= n for c in counts) for n in (20, 30, 50, 60)},
        }
    atomic_json(
        output / "inventory.json",
        {
            "sources": summary,
            "metadata_sha256": metadata_hashes,
            "scope": "Complete game tables; bounded first shards for embedded audio sources. Genshin durations checked after decode.",
        },
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def group_candidates(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["character_group"]].setdefault(row["text"], row)
    return {key: list(value.values()) for key, value in groups.items()}


def character_order(groups, source, cfg):
    works = defaultdict(list)
    for group, rows in groups.items():
        if rows[0]["source"] == source and len(rows) >= cfg["minimum_clips"]:
            works[rows[0]["work_id"]].append(group)
    rng = random.Random(f"{cfg['seed']}:{source}")
    for values in works.values():
        rng.shuffle(values)
        # Favor enough reserve clips without allowing one work to dominate.
        values.sort(
            key=lambda group: min(len(groups[group]), cfg["candidate_clips_per_character"]),
            reverse=True,
        )
    work_names = sorted(works)
    rng.shuffle(work_names)
    ordered = []
    for i in range(max((len(v) for v in works.values()), default=0)):
        ordered.extend(works[w][i] for w in work_names if i < len(works[w]))
    return ordered


def make_plan(cfg, output):
    groups = group_candidates(read_jsonl(output / "candidates.jsonl"))
    order = {source: character_order(groups, source, cfg) for source in SOURCES}
    quotas = {s: min(len(order[s]), cfg["preferred_characters"][s]) for s in SOURCES}
    while sum(quotas.values()) < cfg["target_characters"]:
        available = [s for s in SOURCES if quotas[s] < len(order[s])]
        if not available:
            break
        source = min(available, key=lambda s: quotas[s] / cfg["preferred_characters"][s])
        quotas[source] += 1
    if sum(quotas.values()) < cfg["minimum_characters"]:
        raise ValueError(f"Expand metadata_shards: only {sum(quotas.values())} eligible characters")
    selected = []
    records = []
    for source in SOURCES:
        for rank, group in enumerate(
            order[source][: quotas[source] + cfg["backup_characters_per_source"]]
        ):
            rows = sorted(groups[group], key=lambda r: (r["source_file"], r["row_index"]))
            random.Random(f"{cfg['seed']}:{group}").shuffle(rows)
            rows = rows[: cfg["candidate_clips_per_character"]]
            selected.extend(rows)
            records.append(
                {
                    "character_group": group,
                    "source": source,
                    "source_rank": rank,
                    "backup": rank >= quotas[source],
                    "candidate_clips": len(rows),
                }
            )
    write_jsonl(output / "download_plan.jsonl", selected)
    atomic_json(
        output / "character_plan.json",
        {
            "quotas": quotas,
            "characters": records,
            "candidate_clips": len(selected),
            "candidate_fingerprint": fingerprint(read_jsonl(output / "candidates.jsonl")),
        },
    )
    print(
        json.dumps(
            {
                "quotas": quotas,
                "characters_including_backups": len(records),
                "candidate_clips": len(selected),
            }
        ),
        flush=True,
    )


def download(cfg, output):
    import numpy as np
    import pyarrow.parquet as pq
    import requests
    import soundfile as sf
    from huggingface_hub import HfFileSystem

    plan = read_jsonl(output / "download_plan.jsonl")
    saved_path, error_path = output / "downloaded.jsonl", output / "rejected.jsonl"
    saved = {r["sample_id"]: r for r in read_jsonl(saved_path)} if saved_path.exists() else {}
    rejected = (
        {r["sample_id"]: r for r in read_jsonl(error_path) if not r.get("retryable")}
        if error_path.exists()
        else {}
    )
    pending = [r for r in plan if r["sample_id"] not in saved and r["sample_id"] not in rejected]
    for source in SOURCES:
        (output / "audio" / source).mkdir(parents=True, exist_ok=True)
    local = threading.local()

    def save(row, blob, suffix):
        wave, sr = decode_audio(blob, suffix)
        seconds = len(wave) / sr
        peak = float(np.abs(wave).max())
        rms = float(np.sqrt(np.mean(wave.astype("float64") ** 2)))
        if not cfg["min_seconds"] <= seconds <= cfg["max_seconds"]:
            raise ValueError("duration_out_of_range")
        if rms < cfg["minimum_rms"]:
            raise ValueError("silent_audio")
        if peak >= cfg["maximum_peak_exclusive"]:
            raise ValueError("full_scale_or_saturated")
        path = output / "audio" / row["source"] / (row["sample_id"] + ".flac")
        temporary = path.with_suffix(".tmp")
        sf.write(temporary, wave, sr, subtype="PCM_24", format="FLAC")
        temporary.replace(path)
        pcm = hashlib.sha256(
            wave.mean(axis=1).astype("<f4").tobytes() + str(sr).encode()
        ).hexdigest()
        return {
            **row,
            "audio_path": str(path.relative_to(output)),
            "sha256": file_sha256(path),
            "original_sha256": hashlib.sha256(blob).hexdigest(),
            "pcm_sha256": pcm,
            "duration_seconds": seconds,
            "sample_rate": sr,
            "channels": wave.shape[1],
            "peak_abs": peak,
            "rms": rms,
            "quality_status": "decode_checked_not_ASR_or_perceptually_audited",
        }

    def decode_one(row, blob, suffix):
        try:
            return save(row, blob, suffix), None
        except (ValueError, RuntimeError, sf.LibsndfileError) as exc:
            return None, {"sample_id": row["sample_id"], "reason": str(exc), "retryable": False}

    def fetch_url(row):
        if not hasattr(local, "session"):
            local.session = requests.Session()
        for attempt in range(4):
            try:
                with local.session.get(row["metadata"]["file_url"], timeout=(15, 90)) as response:
                    response.raise_for_status()
                    blob = response.content
                if len(blob) > 16 * 1024**2:
                    raise ValueError("source_audio_exceeds_16_MiB")
                result, error = decode_one(row, blob, Path(row["metadata"]["filename"]).suffix)
                return [result] if result else [], [error] if error else []
            except requests.RequestException as exc:
                if attempt == 3:
                    return [], [
                        {
                            "sample_id": row["sample_id"],
                            "reason": type(exc).__name__,
                            "retryable": True,
                        }
                    ]
                time.sleep(2**attempt)

    def fetch_group(job):
        source, filename, group, rows = job
        repo, revision, _ = SOURCES[source]
        for attempt in range(4):
            try:
                fs = HfFileSystem()
                with fs.open(
                    f"datasets/{repo}@{revision}/{filename}", "rb", block_size=1024**2
                ) as handle:
                    parquet = pq.ParquetFile(handle)
                    offset = sum(parquet.metadata.row_group(i).num_rows for i in range(group))
                    audio = parquet.read_row_group(group, columns=["audio"]).column("audio")
                    results, errors = [], []
                    for row in rows:
                        value = audio[row["row_index"] - offset].as_py()
                        result, error = decode_one(
                            row, value["bytes"], Path(value.get("path") or "audio.wav").suffix
                        )
                        if result:
                            results.append(result)
                        if error:
                            errors.append(error)
                return results, errors
            except Exception as exc:
                if attempt == 3:
                    return [], [
                        {
                            "sample_id": r["sample_id"],
                            "reason": f"parquet:{type(exc).__name__}:{exc}",
                            "retryable": True,
                        }
                        for r in rows
                    ]
                time.sleep(2**attempt)

    jobs = defaultdict(list)
    direct = []
    for row in pending:
        if SOURCES[row["source"]][2]:
            jobs[(row["source"], row["source_file"], row["row_group"])].append(row)
        else:
            direct.append(row)
    start = time.monotonic()
    print(
        json.dumps(
            {
                "pending": len(pending),
                "remote_audio_groups": len(jobs),
                "direct_files": len(direct),
                "already_saved": len(saved),
            }
        ),
        flush=True,
    )
    # Separate pools bound memory for embedded audio while reusing HTTP connections.
    with (
        ThreadPoolExecutor(max_workers=3) as parquet_pool,
        ThreadPoolExecutor(max_workers=8) as url_pool,
    ):
        futures = [
            parquet_pool.submit(fetch_group, (*key, rows)) for key, rows in sorted(jobs.items())
        ]
        futures.extend(url_pool.submit(fetch_url, row) for row in direct)
        done, errors_count, last_report = 0, 0, start
        for future in as_completed(futures):
            records, errors = future.result()
            append_records(saved_path, records)
            append_records(error_path, errors)
            saved.update({r["sample_id"]: r for r in records})
            done += len(records) + len(errors)
            errors_count += len(errors)
            if time.monotonic() - last_report >= 30 or done == len(pending):
                progress = {
                    "stage": "download",
                    "completed_candidates": done,
                    "pending_at_start": len(pending),
                    "saved_total": len(saved),
                    "rejections_this_run": errors_count,
                    "elapsed_seconds": round(time.monotonic() - start, 1),
                }
                atomic_json(output / "download_status.json", progress)
                print(json.dumps(progress), flush=True)
                last_report = time.monotonic()


def assign_splits(rows, cfg):
    groups = group_candidates(rows)
    assignments = {}
    for source in SOURCES:
        names = sorted(g for g, values in groups.items() if values[0]["source"] == source)
        random.Random(f"{cfg['seed']}:sae:{source}").shuffle(names)
        count = max(1, round(len(names) * cfg["sae_character_split_ratios"][1]))
        for i, name in enumerate(names):
            assignments[name] = "validation" if i < count else "test" if i < count * 2 else "train"
    # The pilot character informed this design, so it is not a held-out SAE character.
    if "arknights:arknights:amiya" in assignments:
        assignments["arknights:arknights:amiya"] = "train"
    for name, values in groups.items():
        values.sort(key=lambda r: r["sample_id"])
        random.Random(f"{cfg['seed']}:utterance:{name}").shuffle(values)
        count = max(2, round(len(values) * cfg["utterance_split_ratios"][1]))
        for i, row in enumerate(values):
            row["utterance_split"] = (
                "validation" if i < count else "test" if i < 2 * count else "train"
            )
            row["sae_split"] = assignments[name]
    return [r for group in sorted(groups) for r in groups[group]]


def curate_rows(rows, characters, curation):
    aliases = curation.get("character_aliases", {})
    excluded_characters = curation.get("exclude_characters", {})
    forbidden = curation.get("exclude_text_characters", [])
    kept, excluded = [], []
    for row in rows:
        if row["character_group"] in excluded_characters:
            excluded.append(
                {"sample_id": row["sample_id"], "reason": "unresolved_character_identity"}
            )
        elif any(marker in row["text"] for marker in forbidden):
            excluded.append(
                {"sample_id": row["sample_id"], "reason": "unresolved_transcript_markup"}
            )
        else:
            if row["character_group"] in aliases:
                row = {
                    **row,
                    "original_character_group": row["character_group"],
                    "character_group": aliases[row["character_group"]],
                }
            kept.append(row)
    merged, seen = [], set()
    for character in characters:
        name = character["character_group"]
        if name in excluded_characters:
            continue
        name = aliases.get(name, name)
        if name not in seen:
            merged.append({**character, "character_group": name})
            seen.add(name)
    return kept, merged, excluded


def finalize(cfg, output):
    plan = json.loads((output / "character_plan.json").read_text())
    saved = {r["sample_id"]: r for r in read_jsonl(output / "downloaded.jsonl")}
    curation_path = output / "curation.json"
    curation = json.loads(curation_path.read_text()) if curation_path.exists() else {}
    curated, plan["characters"], exclusions = curate_rows(
        saved.values(), plan["characters"], curation
    )
    groups = group_candidates(curated)
    seen_pcm, eligible = set(), {}
    for character in plan["characters"]:
        name = character["character_group"]
        rows = sorted(groups.get(name, []), key=lambda r: r["sample_id"])
        random.Random(f"{cfg['seed']}:{name}:final").shuffle(rows)
        chosen, local_pcm = [], set()
        for row in rows:
            if row["pcm_sha256"] in seen_pcm or row["pcm_sha256"] in local_pcm:
                exclusions.append({"sample_id": row["sample_id"], "reason": "duplicate_pcm"})
                continue
            chosen.append(row)
            local_pcm.add(row["pcm_sha256"])
            if len(chosen) == cfg["maximum_clips"]:
                break
        if len(chosen) >= cfg["minimum_clips"]:
            eligible[name] = chosen
            seen_pcm.update(local_pcm)
        else:
            exclusions.append(
                {
                    "character_group": name,
                    "reason": "insufficient_valid_clips",
                    "clips": len(chosen),
                }
            )
    selected_groups = []
    for source in SOURCES:
        names = [
            c["character_group"]
            for c in plan["characters"]
            if c["source"] == source and c["character_group"] in eligible
        ]
        selected_groups.extend(names[: plan["quotas"][source]])
    for character in plan["characters"]:
        name = character["character_group"]
        if len(selected_groups) >= cfg["target_characters"]:
            break
        if name in eligible and name not in selected_groups:
            selected_groups.append(name)
    if len(selected_groups) < cfg["minimum_characters"]:
        raise ValueError(
            f"Only {len(selected_groups)} valid characters; retry failures or expand selection"
        )
    rows = assign_splits([r for g in selected_groups for r in eligible[g]], cfg)
    write_jsonl(output / "manifest.jsonl", rows)
    characters = []
    for name, values in group_candidates(rows).items():
        characters.append(
            {
                "character_group": name,
                "source": values[0]["source"],
                "work_id": values[0]["work_id"],
                "sae_split": values[0]["sae_split"],
                "clips": len(values),
                "seconds": sum(r["duration_seconds"] for r in values),
                "utterance_splits": dict(Counter(r["utterance_split"] for r in values)),
                "caption_clips": sum(bool(r["caption"]) for r in values),
            }
        )
    write_jsonl(output / "characters.jsonl", characters)
    for split in ("train", "validation", "test"):
        write_jsonl(
            output / f"utterance_{split}.jsonl", [r for r in rows if r["utterance_split"] == split]
        )
        write_jsonl(
            output / f"sae_{split}_characters.jsonl",
            [r for r in characters if r["sae_split"] == split],
        )
    write_jsonl(output / "selection_exclusions.jsonl", exclusions)
    summary = {
        "characters": len(characters),
        "clips": len(rows),
        "hours": sum(r["duration_seconds"] for r in rows) / 3600,
        "clips_per_character_min_max": [
            min(c["clips"] for c in characters),
            max(c["clips"] for c in characters),
        ],
        "sources": {
            s: {
                "characters": sum(c["source"] == s for c in characters),
                "clips": sum(r["source"] == s for r in rows),
                "hours": sum(r["duration_seconds"] for r in rows if r["source"] == s) / 3600,
            }
            for s in SOURCES
        },
        "utterance_splits": dict(Counter(r["utterance_split"] for r in rows)),
        "sae_character_splits": dict(Counter(c["sae_split"] for c in characters)),
        "audio_bytes": sum((output / r["audio_path"]).stat().st_size for r in rows),
        "manifest_sha256": file_sha256(output / "manifest.jsonl"),
        "manifest_fingerprint": fingerprint(rows),
        "quality_scope": "All audio decoded; duration/finite/RMS/peak checked; duplicate text within character and exact decoded PCM removed. No ASR or exhaustive perceptual audit.",
        "caption_policy": cfg["caption_policy"],
        "curation_sha256": file_sha256(curation_path) if curation_path.exists() else None,
        "cache_complete": False,
    }
    atomic_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def cache_dataset(cfg, output, root):
    import soundfile as sf
    import torch
    import torchaudio
    from safetensors.torch import load_file, save_file

    from irodori_tts.codec import DACVAECodec
    from irodori_tts.duration import build_duration_features
    from irodori_tts.palette_runtime import load_base

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA access is required for dataset caching")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    # TF32 convolution kernels can introduce batch-size-dependent codec errors.
    torch.backends.cudnn.allow_tf32 = False
    os.environ.update(
        HF_HUB_CACHE=str(root / "hub"),
        HF_XET_CACHE=str(root / "xet"),
        TORCH_HOME=str(root / "torch"),
        IRODORI_SDPA_CUDNN="0",
    )
    rows = read_jsonl(output / "manifest.jsonl")
    assets = json.loads((root / "models.json").read_text())
    for value in assets.values():
        if file_sha256(Path(value["path"])) != value["sha256"]:
            raise ValueError("Base model/codec hash changed")
    identity = {
        "schema": "speaker_inversion_dataset_v1",
        "manifest": fingerprint(rows),
        "assets": assets,
        "codec_normalize_db": -16,
        "text_precision": "bf16",
        "latent_precision": "fp32",
        "codec_cudnn_tf32": False,
    }
    directory = root / "speaker_inversion_datasets" / fingerprint(identity)[:16]
    directory.mkdir(parents=True, exist_ok=True)
    require_space(root, extra_bytes=5 * 1024**3)
    pointer = {"directory": str(directory), "identity": identity, "complete": False}
    atomic_json(output / "cache.json", pointer)
    for source in SOURCES:
        (directory / source).mkdir(exist_ok=True)
    base, tokenizer = load_base(assets["base"]["path"])
    # The speaker reference encoder is not needed for direct learned-token conditioning.
    base.speaker_encoder = None
    codec = DACVAECodec.load(assets["codec"]["path"], dtype=torch.float32)
    rate = codec.sample_rate / codec.model.hop_length

    def paths(row):
        prefix = directory / row["source"] / row["sample_id"]
        return prefix.with_suffix(".pt"), prefix.with_suffix(".safetensors")

    def prepare_audio(row):
        blob = (output / row["audio_path"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != row["sha256"]:
            raise ValueError(f"Audio hash mismatch: {row['sample_id']}")
        wave, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
        tensor = torch.from_numpy(wave.mean(axis=1).copy())
        if sr != codec.sample_rate:
            tensor = torchaudio.functional.resample(tensor, sr, codec.sample_rate)
        tensor = codec._normalize_loudness(tensor, sample_rate=codec.sample_rate, target_db=-16.0)
        # Reflect-pad EACH utterance exactly as encode_file does, then batch only
        # equal padded lengths. Padding unrelated lengths together changes boundaries.
        tensor = codec.model._pad(tensor[None, None])[0, 0]
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite normalized waveform: {row['sample_id']}")
        return row, tensor

    pending = [r for r in rows if not all(p.is_file() for p in paths(r))]
    pending.sort(key=lambda r: (math.ceil(r["duration_seconds"] * rate), r["sample_id"]))
    start = time.monotonic()
    verified_batching = False
    maximum_batch_error = None
    with torch.no_grad(), ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0, len(pending), 32):
            chunk = pending[offset : offset + 32]
            ids, masks = tokenizer.batch_encode([r["text"] for r in chunk])
            cap_ids, cap_masks = tokenizer.batch_encode([r["caption"] for r in chunk])
            if max(ids.shape[1], cap_ids.shape[1]) > 256:
                raise ValueError("A text/caption exceeds 256 tokens; do not silently truncate")
            for i, row in enumerate(chunk):
                if not row["caption"]:
                    cap_masks[i] = False
            ids, masks, cap_ids, cap_masks = [
                v.to(base.device) for v in (ids, masks, cap_ids, cap_masks)
            ]
            text_state, _, _, _, caption_state, _ = base.encode_conditions(
                ids,
                masks,
                None,
                None,
                caption_input_ids=cap_ids,
                caption_mask=cap_masks,
                speaker_state_override=torch.zeros(
                    len(chunk), cfg["speaker_tokens"], base.cfg.speaker_dim, device=base.device
                ),
            )
            features = build_duration_features(
                [r["text"] for r in chunk],
                token_counts=masks.sum(dim=1),
                max_text_len=256,
                has_speaker=[True] * len(chunk),
            )
            conditions = {}
            for i, row in enumerate(chunk):
                tm, cm = masks[i], cap_masks[i]
                cstate = (
                    caption_state[i, cm]
                    if cm.any()
                    else torch.zeros(
                        1, base.cfg.caption_dim_resolved, device=base.device, dtype=base.dtype
                    )
                )
                conditions[row["sample_id"]] = {
                    "text_ids": ids[i, tm].cpu().contiguous(),
                    "text": text_state[i, tm].cpu().contiguous(),
                    "text_mask": torch.ones(int(tm.sum()), dtype=torch.bool),
                    "caption_ids": cap_ids[i, cm].cpu().contiguous()
                    if cm.any()
                    else torch.zeros(1, dtype=torch.long),
                    "caption": cstate.cpu().contiguous(),
                    "caption_mask": torch.ones(int(cm.sum()), dtype=torch.bool)
                    if cm.any()
                    else torch.zeros(1, dtype=torch.bool),
                    "has_caption": torch.tensor(bool(row["caption"])),
                    "duration_features": features[i].contiguous(),
                }
            same_lengths = defaultdict(list)
            for row, waveform in pool.map(prepare_audio, chunk):
                same_lengths[len(waveform)].append((row, waveform))
            for pairs in same_lengths.values():
                for batch_start in range(0, len(pairs), 4):
                    batch = pairs[batch_start : batch_start + 4]
                    waves = torch.stack([wave for _, wave in batch])[:, None]
                    latent = (
                        codec.encode_waveform(waves, codec.sample_rate, normalize_db=None)
                        .cpu()
                        .float()
                    )
                    if not verified_batching and len(batch) > 1:
                        original = codec.encode_file(output / batch[0][0]["audio_path"])[0].float()
                        maximum_batch_error = float((latent[0] - original).abs().max())
                        if not torch.allclose(latent[0], original, rtol=1e-4, atol=1e-4):
                            raise ValueError(
                                f"Batched codec differs from ordinary encode_file: {maximum_batch_error}"
                            )
                        verified_batching = True
                    for i, (row, _) in enumerate(batch):
                        value = latent[i].contiguous()
                        if (
                            value.ndim != 2
                            or value.shape[1] != 32
                            or not torch.isfinite(value).all()
                        ):
                            raise ValueError("Invalid real-audio target latent")
                        tensors = conditions[row["sample_id"]]
                        tensors["log_frames"] = torch.log1p(torch.tensor(float(len(value))))
                        if not all(torch.isfinite(v).all() for v in tensors.values()):
                            raise ValueError("Non-finite cached conditions")
                        lp, cp = paths(row)
                        torch.save(value, lp.with_suffix(".pt.tmp"))
                        lp.with_suffix(".pt.tmp").replace(lp)
                        save_file(
                            tensors,
                            str(cp.with_suffix(".safetensors.tmp")),
                            metadata={"audio_sha256": row["sha256"]},
                        )
                        cp.with_suffix(".safetensors.tmp").replace(cp)
            completed = min(offset + len(chunk), len(pending))
            if offset == 0 or completed % 512 == 0 or completed == len(pending):
                status = {
                    "stage": "cache",
                    "completed_this_run": completed,
                    "pending_at_start": len(pending),
                    "elapsed_seconds": round(time.monotonic() - start, 1),
                }
                atomic_json(output / "cache_status.json", status)
                print(json.dumps(status), flush=True)
    train_rows = []
    tensor_bytes = 0
    for row in rows:
        lp, cp = paths(row)
        values = load_file(str(cp))
        frames = round(float(values["log_frames"].expm1()))
        tensor_bytes += lp.stat().st_size + cp.stat().st_size
        train_rows.append(
            {
                "sample_id": row["sample_id"],
                "character_group": row["character_group"],
                "speaker_id": row["character_group"],
                "source": row["source"],
                "text": row["text"],
                "caption": row["caption"],
                "latent_path": str(lp),
                "condition_path": str(cp),
                "num_frames": frames,
                "utterance_split": row["utterance_split"],
                "sae_split": row["sae_split"],
                "latent_sha256": file_sha256(lp),
                "condition_sha256": file_sha256(cp),
            }
        )
    write_jsonl(directory / "manifest.jsonl", train_rows)
    write_jsonl(output / "training_manifest.jsonl", train_rows)
    characters = []
    for name, values in group_candidates(train_rows).items():
        character_dir = (
            output / "character_manifests" / hashlib.sha256(name.encode()).hexdigest()[:16]
        )
        character_dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "validation", "test"):
            write_jsonl(
                character_dir / f"{split}.jsonl",
                [r for r in values if r["utterance_split"] == split],
            )
        characters.append(
            {
                "character_group": name,
                "source": values[0]["source"],
                "sae_split": values[0]["sae_split"],
                "manifest_directory": str(character_dir),
                "clips": len(values),
            }
        )
    write_jsonl(output / "training_characters.jsonl", characters)
    for split in ("train", "validation", "test"):
        write_jsonl(
            output / f"training_{split}.jsonl",
            [r for r in train_rows if r["utterance_split"] == split],
        )
    pointer.update(
        complete=True,
        clips=len(train_rows),
        frames_per_second=rate,
        tensor_bytes=tensor_bytes,
        training_manifest_sha256=file_sha256(output / "training_manifest.jsonl"),
        codec_batching_checked=verified_batching,
        codec_batching_max_abs_error=maximum_batch_error,
    )
    atomic_json(output / "cache.json", pointer)
    summary = json.loads((output / "summary.json").read_text())
    summary.update(
        cache_complete=True, cache_directory=str(directory), cache_tensor_bytes=tensor_bytes
    )
    atomic_json(output / "summary.json", summary)
    print(
        json.dumps(
            {"cache_complete": True, "clips": len(train_rows), "tensor_gib": tensor_bytes / 1024**3}
        ),
        flush=True,
    )


def verify_dataset(cfg, output):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    torch.set_num_threads(4)
    rows = read_jsonl(output / "manifest.jsonl")
    training = read_jsonl(output / "training_manifest.jsonl")
    pointer = json.loads((output / "cache.json").read_text())
    assert pointer["complete"] and pointer["identity"]["manifest"] == fingerprint(rows)
    assert pointer["training_manifest_sha256"] == file_sha256(output / "training_manifest.jsonl")
    by_id = {r["sample_id"]: r for r in rows}
    assert len(by_id) == len(rows) == len(training)
    assert {r["sample_id"] for r in training} == set(by_id)
    assert len({r["pcm_sha256"] for r in rows}) == len(rows)
    groups = group_candidates(rows)
    assert cfg["minimum_characters"] <= len(groups) <= cfg["target_characters"]
    for values in groups.values():
        assert cfg["minimum_clips"] <= len(values) <= cfg["maximum_clips"]
        assert len({r["text"] for r in values}) == len(values)
        assert len({r["sae_split"] for r in values}) == 1
        assert {r["utterance_split"] for r in values} == {"train", "validation", "test"}
    training_groups = group_candidates(training)
    character_index = read_jsonl(output / "training_characters.jsonl")
    assert len(character_index) == len(groups)
    assert {r["character_group"] for r in character_index} == set(groups)
    for character in character_index:
        values = training_groups[character["character_group"]]
        assert character["clips"] == len(values)
        assert character["sae_split"] == values[0]["sae_split"]
        for split in ("train", "validation", "test"):
            assert read_jsonl(Path(character["manifest_directory"]) / f"{split}.jsonl") == [
                r for r in values if r["utterance_split"] == split
            ]
    for split in ("train", "validation", "test"):
        assert read_jsonl(output / f"training_{split}.jsonl") == [
            r for r in training if r["utterance_split"] == split
        ]
    for index, row in enumerate(training, 1):
        original = by_id[row["sample_id"]]
        assert all(
            row[k] == original[k]
            for k in ("text", "caption", "character_group", "utterance_split", "sae_split")
        )
        assert row["speaker_id"] == row["character_group"] and row["source"] == original["source"]
        lp, cp = Path(row["latent_path"]), Path(row["condition_path"])
        assert (
            file_sha256(lp) == row["latent_sha256"] and file_sha256(cp) == row["condition_sha256"]
        )
        latent = torch.load(lp, map_location="cpu", weights_only=True)
        assert latent.shape == (row["num_frames"], 32) and torch.isfinite(latent).all()
        tensors = load_file(str(cp))
        assert all(torch.isfinite(t).all() for t in tensors.values())
        assert bool(tensors["caption_mask"].any()) == bool(row["caption"])
        assert bool(tensors["has_caption"]) == bool(row["caption"])
        assert tensors["text"].shape[0] == len(tensors["text_ids"])
        assert tensors["text"].shape[1] == tensors["caption"].shape[1] == 512
        with safe_open(str(cp), framework="pt") as f:
            assert f.metadata()["audio_sha256"] == original["sha256"]
        if index % 5000 == 0:
            print(
                json.dumps({"stage": "verify", "checked": index, "total": len(training)}),
                flush=True,
            )
    result = {
        "verified": True,
        "characters": len(groups),
        "clips": len(rows),
        "utterance_text_disjoint_within_character": True,
        "sae_character_splits_disjoint": True,
        "unique_decoded_pcm": True,
        "latent_and_condition_hashes_verified": True,
        "all_tensors_finite": True,
        "missing_captions_masked": True,
        "character_and_split_manifests_verified": True,
        "training_manifest": str(output / "training_manifest.jsonl"),
        "quality_limit": "Automatic checks only; no exhaustive listening/ASR verification.",
    }
    atomic_json(output / "verification.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("inventory", "plan", "download", "finalize", "cache", "verify")
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/speaker_inversion_dataset_v1.json")
    )
    parser.add_argument("--output", type=Path, default=Path("data/speaker_inversion/dataset_v1"))
    parser.add_argument(
        "--cache-root", type=Path, default=Path("/home/plat/.cache/irodori-palette")
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    rules = json.loads(Path("configs/palette_characters.json").read_text())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "tmp"
    temporary.mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(temporary)
    tempfile.tempdir = str(temporary)
    settings = {"config": cfg, "sources": SOURCES, "character_rules": rules}
    settings = json.loads(json.dumps(settings))
    if (output / "settings.json").exists() and json.loads(
        (output / "settings.json").read_text()
    ) != settings:
        raise ValueError("Settings changed; use a new output directory")
    atomic_json(output / "settings.json", settings)
    require_space(output, reserve_gib=10)
    if args.stage == "inventory":
        inventory(cfg, output, rules)
    elif args.stage == "plan":
        make_plan(cfg, output)
    elif args.stage == "download":
        download(cfg, output)
    elif args.stage == "finalize":
        source_curation = Path("configs/speaker_inversion_dataset_v1_curation.json")
        if source_curation.exists():
            destination_curation = output / "curation.json"
            if (
                destination_curation.exists()
                and destination_curation.read_bytes() != source_curation.read_bytes()
            ):
                raise ValueError("Curation changed; use a new output directory")
            shutil.copy2(source_curation, destination_curation)
        finalize(cfg, output)
    elif args.stage == "cache":
        cache_dataset(cfg, output, args.cache_root.resolve())
    else:
        verify_dataset(cfg, output)


if __name__ == "__main__":
    main()
