"""Speaker-code SAE conditioning for the Palette editor."""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from .palette import TopKSAE

FORMAT = "irodori.speaker_code_palette.v1"
WC_FORMAT = "irodori.speaker_residual_palette.v1"
WC_SAE_FORMAT = "irodori.speaker_residual_code_sae_palette.v1"


def bundle_metadata(path: Path):
    with safe_open(path, framework="pt") as handle:
        metadata = handle.metadata() or {}
    if metadata.get("format") not in (FORMAT, WC_FORMAT, WC_SAE_FORMAT):
        raise ValueError(f"Speaker-code Palette形式が一致しません: {path}")
    return metadata


def checked_draw_count(count, maximum):
    if (
        isinstance(count, bool)
        or not isinstance(count, (int, float, np.integer, np.floating))
        or not 1 <= count <= maximum
        or int(count) != count
    ):
        raise ValueError(f"抽選する特徴数は1〜{maximum:,}の整数で指定してください。")
    return int(count)


class TrainingFeatureSampler:
    """Draw distinct features with inclusion probabilities proportional to training counts, capped at one."""

    def __init__(self, activations, population, features, k, *, signed=False, require_full_k=True):
        if (
            population < 1
            or activations.shape != (population, features)
            or not np.isfinite(activations).all()
            or (not signed and (activations < 0).any())
            or not 1 <= k <= features
        ):
            raise ValueError("学習キャラの活性値とSAEのTop-K設定が一致しません。")
        counts_per_character = np.count_nonzero(activations, axis=1)
        if (counts_per_character > k).any() or (
            require_full_k and (counts_per_character < k).any()
        ):
            raise ValueError("学習キャラの活性値とSAEのTop-K設定が一致しません。")
        self.k = k
        self.strengths = [column[column != 0] for column in activations.T]
        self.counts = np.array([len(values) for values in self.strengths])
        active = np.flatnonzero(self.counts)
        self.by_frequency = active[np.argsort(-self.counts[active], kind="stable")]

    def draw(self, rng, count=None):
        if count is None:
            count = min(self.k, len(self.by_frequency))
        maximum = len(self.by_frequency)
        count = checked_draw_count(count, maximum)

        # Include any feature whose proportional share exceeds one, then
        # redistribute the remaining slots among the other observed features.
        slots = int(count)
        total = self.counts.sum()
        certain = 0
        for feature in self.by_frequency:
            weight = self.counts[feature]
            if weight * slots <= total:
                break
            total -= weight
            slots -= 1
            certain += 1

        # Systematic sampling with integer intervals avoids rounding at the
        # boundaries. Each interval is now at most one stride long.
        order = rng.permutation(self.by_frequency[certain:])
        ends = np.cumsum(self.counts[order]) * slots
        positions = rng.integers(total) + total * np.arange(slots)
        sampled = order[np.searchsorted(ends, positions, side="right")]
        selected = np.concatenate((self.by_frequency[:certain], sampled))
        result = np.zeros(len(self.counts), dtype=np.float32)
        for feature in selected:
            result[feature] = rng.choice(self.strengths[feature])
        return result


class RankedFeatureSampler:
    """For dense W/C activations, measure top-|h| inclusion at the requested count."""

    def __init__(self, training):
        if training.ndim != 2 or not len(training) or not np.isfinite(training).all():
            raise ValueError("共同学習キャラの中間活性が無効です。")
        self.training = training
        self.order = np.argsort(-np.abs(training), axis=1, kind="stable")
        self.maximum = int(np.count_nonzero(training, axis=1).min())

    def draw(self, rng, count):
        count = checked_draw_count(count, self.maximum)
        indices = self.order[:, :count]
        ranked = np.zeros_like(self.training)
        np.put_along_axis(
            ranked, indices, np.take_along_axis(self.training, indices, axis=1), axis=1
        )
        sampler = TrainingFeatureSampler(ranked, *ranked.shape, count, signed=True)
        return sampler.draw(rng)


class SpeakerCodePalette(torch.nn.Module):
    def __init__(self, path, base_sha256):
        super().__init__()
        meta = bundle_metadata(path)
        if meta["base_sha256"] != base_sha256:
            raise ValueError("キャラコードとベースモデルが一致しません。")
        self.config = json.loads(meta["model"])
        self.sae = TopKSAE(**self.config)
        characters = json.loads(meta["characters"])
        self.indices = {key: i for i, (_, key) in enumerate(characters)}
        self.sampler = None
        with safe_open(path, framework="pt") as handle:
            self.sae.load_state_dict({key: handle.get_tensor(key) for key in self.sae.state_dict()})
            self.register_buffer("codes", handle.get_tensor("C"))
            self.register_buffer("basis", handle.get_tensor("W"))
            self.mode = None
            if meta["format"] == WC_SAE_FORMAT:
                self.mode = meta["mode"]
                self.register_buffer("up", handle.get_tensor("up"))
                self.register_buffer("down", handle.get_tensor("down"))
                if (
                    self.mode not in ("linear", "gelu")
                    or self.basis.ndim != 3
                    or self.up.ndim != 2
                    or self.up.shape[0] != self.config["dim"]
                    or self.down.shape
                    != (self.basis.shape[0], self.up.shape[1], self.basis.shape[2])
                ):
                    raise ValueError("SAEのキャラコードと残差分岐の形状が一致しません。")
            if "sampling_population" in meta:
                self.sampler = TrainingFeatureSampler(
                    handle.get_tensor("train_activations").numpy(),
                    int(meta["sampling_population"]),
                    self.config["features"],
                    self.config["k"],
                    require_full_k=meta["format"] != WC_SAE_FORMAT,
                )
        if (
            self.config["num_tokens"] != 1
            or len(self.indices) != len(characters)
            or self.codes.shape != (len(characters), self.config["dim"])
            or self.basis.ndim != 3
            or self.basis.shape[1] != self.config["dim"]
        ):
            raise ValueError("キャラコード・共有行列・SAEの形状が一致しません。")

    def character_features(self, key):
        if key not in self.indices:
            raise ValueError("キャラクターを選択してください。")
        return self.sae.encode(self.codes[self.indices[key]][None, None, :])[0]

    def decode(self, features):
        codes = self.sae.decode(features)[:, 0]
        tokens = torch.einsum("br,trd->btd", codes, self.basis)
        if self.mode is not None:
            h = codes @ self.up
            if self.mode == "gelu":
                h = 2 * torch.nn.functional.gelu(h)
            tokens = tokens + torch.einsum("bh,thd->btd", h, self.down)
        return tokens


class ResidualSpeakerPalette(torch.nn.Module):
    """Edit a character's projected middle layer while retaining its skip tokens."""

    def __init__(self, path, base_sha256):
        super().__init__()
        meta = bundle_metadata(path)
        if meta["format"] != WC_FORMAT or meta["base_sha256"] != base_sha256:
            raise ValueError("W/Cモデルの形式またはベースモデルが一致しません。")
        self.config = json.loads(meta["model"])
        characters = json.loads(meta["characters"])
        self.indices = {key: i for i, (_, key) in enumerate(characters)}
        with safe_open(path, framework="pt") as f:
            for key in ("activations", "skip_tokens", "down"):
                self.register_buffer(key, f.get_tensor(key))
        if (
            len(self.indices) != len(characters)
            or self.down.ndim != 3
            or self.activations.shape != (len(characters), self.config["features"])
            or self.down.shape[1] != self.config["features"]
            or self.skip_tokens.shape != (len(characters), self.down.shape[0], self.down.shape[2])
        ):
            raise ValueError("キャラと中間活性・共有写像の形状が一致しません。")

        self.sampler = None
        if "joint_characters" in meta:
            population = int(meta["joint_characters"])
            if not 1 <= population <= len(characters):
                raise ValueError("共同学習キャラ数が無効です。")
            self.sampler = RankedFeatureSampler(self.activations[:population].numpy())

    def _index(self, key):
        if key not in self.indices:
            raise ValueError("キャラクターを選択してください。")
        return self.indices[key]

    def character_features(self, key):
        return self.activations[self._index(key)]

    def decode_character(self, features, key):
        return self.skip_tokens[self._index(key)] + torch.einsum("bh,thd->btd", features, self.down)
