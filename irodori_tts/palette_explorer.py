"""Read-only, held-out character/feature statistics for the Palette WebUI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .palette_io import safe_relative
from .palette_ui import feature_index

SOURCES = {"arknights": "Arknights", "fgo": "FGO", "genshin": "Genshin", "eroge_v2": "eroge_v2"}
SPLITS = {"test": {"test"}, "validation": {"validation"}, "all": {"test", "validation"}}


def character_name(row):
    meta = row.get("metadata", {})
    for key in ("char_jpname", "speaker", "char_name", "char_id"):
        if meta.get(key) is not None:
            name = str(meta[key])
            break
    else:
        name = row["character_group"].split(":")[-1]
    if row["source"] == "eroge_v2":
        name = f"{row['work_id']} / {name}"
    return f"{SOURCES.get(row['source'], row['source'])} · {name}"


class ExplorerData:
    def __init__(self, metadata, indices, values, root):
        self.metadata, self.clips, self.root = metadata, metadata["clips"], Path(root)
        self.count = metadata["feature_count"]
        indices, values = np.asarray(indices), np.asarray(values, dtype=np.float32)
        if (
            indices.shape != values.shape
            or indices.ndim != 2
            or len(indices) != len(self.clips)
            or not np.issubdtype(indices.dtype, np.integer)
            or (indices < 0).any()
            or (indices >= self.count).any()
            or not np.isfinite(values).all()
            or (values < 0).any()
        ):
            raise ValueError("探索データの特徴配列が不正です。再作成してください。")
        self.values = np.zeros((len(indices), self.count), dtype=np.float32)
        self.groups = {}
        self.clip_index = {}
        for i, row in enumerate(self.clips):
            if row["split"] not in ("test", "validation"):
                raise ValueError("学習キャラを探索データに含めることはできません。")
            if row["sample_id"] in self.clip_index:
                raise ValueError("探索データに重複した音声があります。")
            active = indices[i][values[i] > 0]
            if len(np.unique(active)) != len(active):
                raise ValueError("探索データに重複した特徴があります。")
            self.values[i, indices[i]] = values[i]
            self.groups.setdefault(row["character_group"], []).append(i)
            self.clip_index[row["sample_id"]] = i
        self.labels = {}
        for key, group in self.groups.items():
            if len({(self.clips[i]["split"], self.clips[i]["source"]) for i in group}) != 1:
                raise ValueError("同じキャラのsplitまたは出典が一致しません。")
            self.labels[key] = self.clips[group[0]]["character_label"]
        if len(set(self.labels.values())) != len(self.labels):
            self.labels = {key: f"{label} [{key}]" for key, label in self.labels.items()}
        self.by_label = {label: key for key, label in self.labels.items()}

    def characters(self, split="test", source="all"):
        if split not in SPLITS or source not in ("all", *SOURCES):
            raise ValueError("表示するデータ範囲と出典を選択してください。")
        return sorted(
            (
                key
                for key, group in self.groups.items()
                if self.clips[group[0]]["split"] in SPLITS[split]
                and (source == "all" or self.clips[group[0]]["source"] == source)
            ),
            key=lambda key: self.labels[key],
        )

    def scope(self, split, source):
        keys = self.characters(split, source)
        rows = [i for key in keys for i in self.groups[key]]
        hits = (self.values[rows] > 0).sum(0)
        active = np.flatnonzero(hits)
        frequent = sorted(active.tolist(), key=lambda i: (-int(hits[i]), i))[:100]
        return keys, rows, hits, frequent

    def activation_statistics(self, split="test", source="all"):
        keys, rows, hits, frequent = self.scope(split, source)
        active = int(np.count_nonzero(hits))
        return {
            "characters": len(keys),
            "clips": len(rows),
            "features": self.count,
            "active": active,
            "inactive": self.count - active,
            "total_firings": int(hits.sum()),
            "mean": float(hits.mean()),
            "median": float(np.median(hits)),
            "maximum": int(hits.max()),
            "hits": hits.tolist(),
            "top_indices": frequent[:20],
            "histogram": np.bincount(hits).tolist(),
        }

    def character(self, key, split, source, order="mean"):
        if key not in self.characters(split, source):
            raise ValueError("この表示範囲からキャラを選び直してください。")
        ids = self.groups[key]
        x = self.values[ids]
        hits, mean, maximum = (x > 0).sum(0), x.mean(0), x.max(0)
        candidates = np.flatnonzero(hits).tolist()
        if order not in ("mean", "frequency", "maximum"):
            raise ValueError("並び順を選択してください。")
        primary = {"mean": mean, "frequency": hits / len(ids), "maximum": maximum}[order]
        ranked = sorted(candidates, key=lambda i: (-float(primary[i]), -float(mean[i]), i))
        table = [
            [
                i,
                f"{hits[i]}/{len(ids)}",
                round(float(100 * hits[i] / len(ids)), 2),
                float(mean[i]),
                float(maximum[i]),
            ]
            for i in ranked
        ]
        return table, [self.clips[i] for i in ids]

    def neuron(self, value, split, source, order="mean"):
        index = feature_index(value, self.count)
        if order not in ("mean", "frequency", "maximum"):
            raise ValueError("並び順を選択してください。")
        results = []
        for key in self.characters(split, source):
            x = self.values[self.groups[key], index]
            hits = int((x > 0).sum())
            if hits:
                results.append(
                    {
                        "key": key,
                        "hits": hits,
                        "clips": len(x),
                        "frequency": hits / len(x),
                        "mean": float(x.mean()),
                        "maximum": float(x.max()),
                    }
                )
        results.sort(key=lambda row: (-row[order], -row["mean"], self.labels[row["key"]]))
        table = [
            [
                self.labels[r["key"]],
                f"{r['hits']}/{r['clips']}",
                round(100 * r["frequency"], 2),
                r["mean"],
                r["maximum"],
            ]
            for r in results
        ]
        return table, results

    def clip(self, sample_id, character, split, source):
        if character not in self.characters(split, source):
            raise ValueError("この表示範囲からキャラを選び直してください。")
        i = self.clip_index.get(sample_id)
        if i not in self.groups[character]:
            raise ValueError("選択したキャラの音声を選び直してください。")
        row = self.clips[i]
        path = safe_relative(self.root, row["audio_path"])
        if not path.is_file():
            raise ValueError("試聴用音声がありません。探索データを再作成してください。")
        values = self.values[i]
        active = sorted(np.flatnonzero(values).tolist(), key=lambda j: (-float(values[j]), j))
        return str(path), row["transcript"], [[j, float(values[j])] for j in active]


class ExplorerStore:
    def __init__(self, root, choices):
        self.root, self.models, self.loaded = Path(root), {}, {}
        path = self.root / "catalog.json"
        if not path.is_file():
            return
        for name, entry in json.loads(path.read_text())["models"].items():
            if name not in choices:
                continue
            choice = choices[name]
            if choice.resampler is None:
                continue
            # The preparer verifies SHA-256. Refuse a changed checkpoint on restart.
            if all(
                str(path.resolve()) == entry[key]["path"]
                and path.stat().st_size == entry[key]["size"]
                and path.stat().st_mtime_ns == entry[key]["mtime_ns"]
                for key, path in (("sae", choice.sae), ("resampler", choice.resampler))
            ):
                self.models[name] = entry

    def get(self, name):
        if name not in self.models:
            raise ValueError("評価データのあるモデルを選択してください。")
        if name not in self.loaded:
            entry = self.models[name]
            meta = json.loads(safe_relative(self.root, entry["metadata"]).read_text())
            with np.load(safe_relative(self.root, entry["arrays"]), allow_pickle=False) as data:
                self.loaded[name] = ExplorerData(meta, data["indices"], data["values"], self.root)
        return self.loaded[name]
