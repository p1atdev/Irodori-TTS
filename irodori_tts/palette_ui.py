"""Session-safe feature editing and cached inference for the Palette WebUI."""

from __future__ import annotations

import gc
import json
import math
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors import safe_open

from .palette_io import atomic_json, file_sha256
from .palette_speaker_codes import (
    WC_FORMAT,
    ResidualSpeakerPalette,
    SpeakerCodePalette,
    bundle_metadata,
)


@dataclass(frozen=True)
class ModelChoice:
    name: str
    resampler: Path | None
    sae: Path
    feature_count: int | None = None
    characters: tuple[tuple[str, str], ...] = ()
    sample_k: int | None = None
    sample_max: int | None = None
    signed: bool = False


def model_choice(name: str, resampler: Path, sae: Path) -> ModelChoice:
    config_path = sae.parent / "config.json"
    count = None
    if config_path.is_file():
        count = json.loads(config_path.read_text())["model"]["features"]
    return ModelChoice(name, resampler, sae, count)


def discover_models(workspace: Path) -> dict[str, ModelChoice]:
    choices = {}
    first = workspace / "data/palette/active_run.json"
    if first.exists():
        run = Path(json.loads(first.read_text())["output"])
        choices["001_sae"] = model_choice("001_sae", run / "resampler/last.pt", run / "sae/last.pt")
    latest = workspace / "data/palette/active_sae_run.json"
    if latest.exists():
        info = json.loads(latest.read_text())
        name = info.get("wandb_name", "最新のSAE")
        choices[name] = model_choice(
            name, Path(info["resampler_checkpoint"]), Path(info["output"]) / "last.pt"
        )
    for manifest in sorted((workspace / "data/palette").glob("active_run_[0-9]*.json")):
        run = Path(json.loads(manifest.read_text())["output"])
        config_path = run / "sae/config.json"
        if not config_path.is_file():
            continue
        config = json.loads(config_path.read_text())
        name = config["train"].get("wandb_name", run.name)
        # Both SAE checkpoints were trained on the final Resampler's tokens.
        # Resampler best.pt belongs to a different feature space.
        for suffix, checkpoint in (("_best", "best.pt"), ("", "last.pt")):
            choices[name + suffix] = model_choice(
                name + suffix, run / "resampler/last.pt", run / "sae" / checkpoint
            )
    choices = {
        key: value
        for key, value in choices.items()
        if value.resampler.is_file() and value.sae.is_file()
    }
    for bundle in sorted(
        (workspace / "outputs/speaker_inversion").glob("*/webui/*.palette.safetensors")
    ):
        meta = bundle_metadata(bundle)
        name = bundle.name.removesuffix(".palette.safetensors")
        characters = tuple((label, key) for label, key in json.loads(meta["characters"]))
        model = json.loads(meta["model"])
        sample_k = sample_max = None
        if meta["format"] == WC_FORMAT and "joint_characters" in meta:
            with safe_open(bundle, framework="numpy") as handle:
                training = handle.get_slice("activations")[: int(meta["joint_characters"])]
                sample_max = int(np.count_nonzero(training, axis=1).min())
                sample_k = min(32, sample_max) if sample_max else None
        elif "sampling_population" in meta:
            with safe_open(bundle, framework="numpy") as handle:
                sample_max = int((handle.get_tensor("train_activations") > 0).any(axis=0).sum())
                sample_k = min(model["k"], sample_max) if sample_max else None
        choices[name] = ModelChoice(
            name,
            None,
            bundle,
            model["features"],
            characters,
            sample_k,
            sample_max,
            signed=meta["format"] == WC_FORMAT,
        )
    return choices


def feature_index(value, count: int) -> int:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("インデックスは整数で指定してください。") from exc
    if not math.isfinite(numeric) or not numeric.is_integer() or not 0 <= numeric < count:
        raise ValueError(f"インデックスは0〜{count - 1:,}の整数で指定してください。")
    return int(numeric)


def feature_strength(value, *, signed=False) -> float:
    message = (
        "強度は有限な数値で指定してください。"
        if signed
        else "強度は有限な0以上の数値で指定してください。"
    )
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if (
        not math.isfinite(numeric)
        or (numeric < 0 and not signed)
        or abs(numeric) > float(np.finfo(np.float32).max)
    ):
        raise ValueError(message)
    return numeric


def original_rows(snapshot: dict) -> list[list]:
    values = snapshot["features"]
    show_all = snapshot.get("signed") and snapshot.get("source") != "random"
    indices = np.arange(len(values)) if show_all else np.flatnonzero(values)
    indices = indices[np.argsort(-np.abs(values[indices]), kind="stable")]
    return [[int(i), float(values[i]), float(values[i])] for i in indices]


def edited_features(snapshot: dict | None, rows) -> np.ndarray:
    if snapshot is None:
        raise ValueError("先に参照音声から特徴を抽出してください。")
    result = np.zeros_like(snapshot["features"], dtype=np.float32)
    if rows is None:
        rows = []
    seen = set()
    for row in rows:
        if len(row) != 3:
            raise ValueError("特徴表はインデックス・抽出時の強度・生成に使う強度の3列です。")
        index = feature_index(row[0], len(result))
        if index in seen:
            raise ValueError(f"インデックス {index} が重複しています。")
        seen.add(index)
        # The displayed original column is not trusted as model input.
        result[index] = feature_strength(row[2], signed=snapshot.get("signed", False))
    return result


def set_feature(snapshot, rows, index, strength):
    values = edited_features(snapshot, rows)
    index = feature_index(index, len(values))
    values[index] = feature_strength(strength, signed=snapshot.get("signed", False))
    order = [feature_index(row[0], len(values)) for row in rows]
    if index not in order:
        order.insert(0, index)
    return [[i, float(snapshot["features"][i]), float(values[i])] for i in order]


def validate_snapshot(snapshot, model_name, audio_path):
    if snapshot is None:
        raise ValueError("先に参照音声から特徴を抽出してください。")
    if snapshot["model_name"] != model_name:
        raise ValueError("SAEを変更しました。選択したモデルで開始し直してください。")
    if snapshot.get("source") in ("manual", "character", "random"):
        return
    if not audio_path or file_sha256(Path(audio_path)) != snapshot["reference_sha256"]:
        raise ValueError("参照音声が変わりました。特徴を抽出し直してください。")


def sparse_values(values):
    return {str(int(i)): float(values[i]) for i in np.flatnonzero(values != 0)}


class PaletteRuntime:
    def __init__(
        self,
        root: Path,
        choices: dict[str, ModelChoice],
        device="cuda",
        precision="bf16",
        *,
        output=None,
    ):
        self.root, self.choices = root, choices
        self.device, self.precision = device, precision
        self.lock = threading.RLock()
        self.base = self.tokenizer = self.codec = None
        self.resamplers, self.saes, self.identities = {}, {}, {}
        self.output = output if output is not None else root / "webui/outputs"

    def _load(self, name, progress):
        from .codec import DACVAECodec
        from .palette_runtime import load_base

        if name not in self.choices:
            raise ValueError("利用できるSAEモデルを選択してください。")
        assets_path = self.root / "models.json"
        if not assets_path.is_file():
            raise ValueError(
                "ベースモデルのキャッシュがありません。先にデータ準備を実行してください。"
            )
        assets = json.loads(assets_path.read_text())
        choice = self.choices[name]
        if choice.resampler is None:
            resampler = None
            if name not in self.saes:
                progress(0.1, desc="キャラコードとモデルを読み込み中")
                meta = bundle_metadata(choice.sae)
                if choice.signed:
                    adapter = ResidualSpeakerPalette(choice.sae, assets["base"]["sha256"])
                    identity = {k: meta[k] for k in ("mode", "joint_sha256", "transfer_sha256")}
                else:
                    adapter = SpeakerCodePalette(choice.sae, assets["base"]["sha256"])
                    identity = {
                        "sae_sha256": meta["sae_sha256"],
                        "basis_checkpoint_sha256": meta["basis_checkpoint_sha256"],
                        "sae_step": int(meta["step"]),
                    }
                self.saes[name] = adapter.to(self.device).eval().requires_grad_(False)
                self.identities[name] = {
                    **identity,
                    "bundle": str(choice.sae),
                    "bundle_sha256": file_sha256(choice.sae),
                    "base_sha256": meta["base_sha256"],
                }
        else:
            resampler = self._load_reference_adapter(choice, assets, progress)
        if self.base is None:
            progress(0.2, desc="音声生成モデルを読み込み中（初回のみ）")
            self.base, self.tokenizer = load_base(
                assets["base"]["path"], self.device, self.precision
            )
        if self.codec is None:
            progress(0.3, desc="音声codecを読み込み中（初回のみ）")
            self.codec = DACVAECodec.load(
                assets["codec"]["path"], device=self.device, dtype=torch.float32
            )
        return resampler, self.saes[name]

    def _load_reference_adapter(self, choice, assets, progress):
        from .palette_runtime import load_adapter

        name = choice.name
        resampler_key = str(choice.resampler.resolve())
        if resampler_key not in self.resamplers:
            progress(0.05, desc="Resamplerを読み込み中")
            resampler, payload = load_adapter(choice.resampler, "resampler", self.device)
            if payload["base_sha256"] != assets["base"]["sha256"]:
                raise ValueError("Resamplerとベースモデルが一致しません。")
            self.resamplers[resampler_key] = resampler.requires_grad_(False)
            del payload
        if name not in self.saes:
            progress(0.1, desc=f"{name}を読み込み中（初回のみ）")
            sae, payload = load_adapter(choice.sae, "sae", self.device)
            resampler_hash = file_sha256(choice.resampler)
            if payload["data_identity"]["resampler_sha256"] != resampler_hash:
                raise ValueError("SAEの学習に使ったResamplerと一致しません。")
            if payload["base_sha256"] != assets["base"]["sha256"]:
                raise ValueError("SAEとベースモデルが一致しません。")
            self.saes[name] = sae.requires_grad_(False)
            self.identities[name] = {
                "sae": str(choice.sae),
                "sae_sha256": file_sha256(choice.sae),
                "resampler": str(choice.resampler),
                "resampler_sha256": resampler_hash,
                "base_sha256": assets["base"]["sha256"],
                "sae_step": payload["step"],
            }
            del payload
            gc.collect()
        return self.resamplers[resampler_key]

    def _feature_snapshot(self, name, features, source, **details):
        return {
            "source": source,
            "model_name": name,
            "features": features,
            "reference_sha256": None,
            "reference_seconds": None,
            "identity": dict(self.identities[name]),
            **details,
        }

    @torch.inference_mode()
    def manual_snapshot(self, name, progress=lambda *args, **kwargs: None):
        """Start from zero SAE activations; decoding still includes the learned bias."""
        if name in self.choices and self.choices[name].signed:
            raise ValueError("W/Cモデルでは先にキャラクターを選択してください。")
        with self.lock:
            _, sae = self._load(name, progress)
            return self._feature_snapshot(
                name, np.zeros(sae.config["features"], dtype=np.float32), "manual"
            )

    @torch.inference_mode()
    def character_snapshot(self, name, character, progress=lambda *args, **kwargs: None):
        choice = self.choices.get(name)
        if choice is None or choice.resampler is not None:
            raise ValueError("キャラコードSAEを選択してください。")
        with self.lock:
            _, adapter = self._load(name, progress)
            features = adapter.character_features(character).float().cpu().numpy().copy()
            return self._feature_snapshot(
                name, features, "character", character=character, signed=choice.signed
            )

    @torch.inference_mode()
    def random_snapshot(
        self, name, progress=lambda *args, **kwargs: None, *, count=None, character=None
    ):
        choice = self.choices.get(name)
        if choice is None or choice.sample_k is None:
            raise ValueError("このSAEにはランダム抽選用の学習データがありません。")
        with self.lock:
            _, adapter = self._load(name, progress)
            rng = np.random.default_rng()
            features = adapter.sampler.draw(rng, choice.sample_k if count is None else count)
            if choice.signed:
                if character is None:
                    character = choice.characters[int(rng.integers(len(adapter.sampler.training)))][
                        1
                    ]
                if character not in adapter.indices:
                    raise ValueError("キャラクターを選び直してください。")
                return self._feature_snapshot(
                    name, features, "random", character=character, signed=True
                )
            return self._feature_snapshot(name, features, "random")

    @torch.inference_mode()
    def extract(self, audio_path, name, progress=lambda *args, **kwargs: None):
        from .palette_runtime import encode_reference

        choice = self.choices.get(name)
        if choice is not None and choice.resampler is None:
            raise ValueError("キャラコードSAEではキャラクターを選択してください。")
        if not audio_path:
            raise ValueError("参照音声をアップロードするか、マイクで録音してください。")
        info = sf.info(audio_path)
        if not 1 <= info.duration <= 120:
            raise ValueError("参照音声は1〜120秒にしてください。")
        wave, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
        if not np.isfinite(wave).all() or np.max(np.abs(wave)) < 1e-6:
            raise ValueError(
                "音声が無音、または無効な値を含んでいます。別の音声を指定してください。"
            )
        with self.lock:
            resampler, sae = self._load(name, progress)
            progress(0.55, desc="参照音声を解析中")
            latent = self.codec.encode_waveform(torch.from_numpy(wave.T.copy()), sample_rate)
            state = encode_reference(self.base, latent)
            mask = torch.ones(state.shape[:2], device=self.device, dtype=torch.bool)
            tokens = resampler(state.float(), mask)
            features = sae.encode(tokens)[0].float().cpu().numpy().copy()
            if not np.isfinite(features).all():
                raise ValueError("特徴に無効な値が含まれています。別の音声で試してください。")
            progress(1, desc="特徴の抽出が完了しました")
            return {
                "source": "reference",
                "model_name": name,
                "features": features,
                "reference_sha256": file_sha256(Path(audio_path)),
                "reference_seconds": info.duration,
                "identity": dict(self.identities[name]),
            }

    @torch.inference_mode()
    def generate(
        self,
        snapshot,
        rows,
        model_name,
        audio_path,
        text,
        seed,
        steps,
        cfg_scale,
        duration_mode,
        seconds,
        max_seconds,
        compare,
        progress=lambda *args, **kwargs: None,
    ):
        from .codec import unpatchify_latent
        from .palette_runtime import duration_log_frames, encode_text
        from .rf import sample_euler_rf_cfg

        if snapshot is None and not audio_path:
            snapshot = self.manual_snapshot(model_name, progress)
        validate_snapshot(snapshot, model_name, audio_path)
        values = edited_features(snapshot, rows)
        text = str(text or "").strip()
        if not text:
            raise ValueError("生成する文章を入力してください。")
        seed = feature_index(seed, 2**32)
        steps = feature_index(steps, 65)
        if steps < 1:
            raise ValueError("生成ステップ数は1以上にしてください。")
        cfg_scale = feature_strength(cfg_scale)
        if cfg_scale > 10:
            raise ValueError("CFGは0〜10にしてください。")
        seconds, max_seconds = feature_strength(seconds), feature_strength(max_seconds)
        if not 2 <= max_seconds <= 60 or (
            duration_mode == "秒数を指定" and not 2 <= seconds <= max_seconds
        ):
            raise ValueError("生成上限は2〜60秒、指定秒数は2秒以上かつ上限以下にしてください。")
        if duration_mode not in ("同じ長さで比較", "特徴から自動予測", "秒数を指定"):
            raise ValueError("長さの決め方を選択してください。")
        with self.lock:
            _, sae = self._load(model_name, progress)
            if snapshot["identity"] != self.identities[model_name]:
                raise ValueError("モデルの重みが変わりました。特徴を抽出し直してください。")
            started = time.monotonic()
            tensors = [
                torch.from_numpy(x.copy()).unsqueeze(0).to(self.device)
                for x in (snapshot["features"], values)
            ]
            # Decode the edited vector directly: re-running TopK here would drop added features.
            if self.choices[model_name].signed:
                speakers = [
                    sae.decode_character(x, snapshot["character"]).to(self.base.dtype)
                    for x in tensors
                ]
            else:
                speakers = [sae.decode(x).to(self.base.dtype) for x in tensors]
            ids, text_mask, text_state, duration_features = encode_text(
                self.base, self.tokenizer, text
            )
            mask = torch.ones(speakers[0].shape[:2], device=self.device, dtype=torch.bool)
            rate = self.codec.sample_rate / self.codec.model.hop_length
            predictions = [
                float(
                    torch.expm1(
                        duration_log_frames(
                            self.base, text_state, text_mask, speaker, mask, duration_features
                        )
                    ).item()
                )
                for speaker in speakers
            ]
            if not all(math.isfinite(x) for x in predictions):
                raise ValueError("発話長を予測できませんでした。特徴の強度を小さくしてください。")
            frames = [
                max(math.ceil(2 * rate), min(math.floor(max_seconds * rate), round(x)))
                for x in predictions
            ]
            if duration_mode == "同じ長さで比較":
                frames[1] = frames[0]
            elif duration_mode == "秒数を指定":
                frames = [round(seconds * rate)] * 2
            output_id = uuid.uuid4().hex
            self.output.mkdir(parents=True, exist_ok=True)
            audio_paths, durations = [None, None], [None, None]
            targets = [0, 1] if compare else [1]
            for position, index in enumerate(targets):
                label = "編集前" if index == 0 else "編集後"
                progress(0.4 + position * 0.25, desc=f"{label}の音声を生成中")
                empty = torch.zeros(1, 1, device=self.device, dtype=torch.long)
                z = sample_euler_rf_cfg(
                    self.base,
                    ids,
                    text_mask,
                    None,
                    None,
                    math.ceil(frames[index] / self.base.cfg.latent_patch_size),
                    caption_input_ids=empty,
                    caption_mask=empty.bool(),
                    speaker_state_override=speakers[index],
                    speaker_mask_override=mask,
                    num_steps=steps,
                    cfg_scale=cfg_scale,
                    cfg_guidance_mode="joint",
                    seed=seed,
                )
                audio = self.codec.decode_latent(
                    unpatchify_latent(
                        z, self.base.cfg.latent_patch_size, self.base.cfg.latent_dim
                    ).float()
                )
                if not torch.isfinite(audio).all():
                    raise ValueError(
                        "音声に無効な値が発生しました。特徴の強度を小さくしてください。"
                    )
                wave = audio[0, 0].float().cpu().numpy()
                path = self.output / f"{output_id}_{'original' if index == 0 else 'edited'}.wav"
                sf.write(path, wave, self.codec.sample_rate, subtype="FLOAT")
                audio_paths[index] = str(path)
                durations[index] = len(wave) / self.codec.sample_rate
            settings = {
                "format_version": 1,
                "model_name": model_name,
                "source": snapshot.get("source", "reference"),
                **snapshot["identity"],
                "reference_sha256": snapshot["reference_sha256"],
                "original_features": sparse_values(snapshot["features"]),
                "edited_features": sparse_values(values),
                "text": text,
                "seed": seed,
                "steps": steps,
                "cfg_scale": cfg_scale,
                "duration_mode": duration_mode,
                "requested_seconds": seconds,
                "max_seconds": max_seconds,
                "predicted_seconds": [x / rate for x in predictions],
                "generated_seconds": durations,
                "active_features": int(np.count_nonzero(values)),
                "audio_paths": audio_paths,
                "elapsed_seconds": time.monotonic() - started,
            }
            if "character" in snapshot:
                settings["character"] = snapshot["character"]
            settings_path = self.output / f"{output_id}.json"
            atomic_json(settings_path, settings)
            progress(1, desc="生成が完了しました")
            return audio_paths[0], audio_paths[1], str(settings_path), settings
