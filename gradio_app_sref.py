#!/usr/bin/env python3
"""Gradio 6.6.0 WebUI for Irodori-TTS-v4.1-Small deterministic sref synthesis."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import secrets
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import gradio as gr
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
EXP003_DIR = PROJECT_ROOT / "exp" / "003_refined_bottleneck_and_knn_mixup_flow"
for _path in (PROJECT_ROOT, EXP003_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from infer_sref import (  # noqa: E402
    DEFAULT_PRIORS_DIR,
    PRIOR_FILE_MAP,
    load_prior_by_name,
    resolve_decoder_ckpt,
)
from model_sref import CanonicalSpeakerBottleneck  # noqa: E402
from prior_sref import BaseSrefPrior  # noqa: E402

from exp.lib.eval_sref import F0_BANDS, compute_audio_health_and_f0  # noqa: E402
from exp.lib.tts import LoadedTTSRuntime, load_tts_runtime, synthesize_with_info  # noqa: E402
from irodori_tts.gradio_emoji_palette import EMOJI_PALETTE_CSS, build_emoji_palette  # noqa: E402
from irodori_tts.inference_runtime import (  # noqa: E402
    default_runtime_device,
    list_available_runtime_devices,
    save_wav,
)

OUTPUTS_WEBUI_DIR = PROJECT_ROOT / "outputs" / "sref_webui"
FAVORITES_PATH = OUTPUTS_WEBUI_DIR / "favorites.json"

MAX_SREF_SEED = 999_999_999
MAX_GACHA_SLOTS = 12
GACHA_COLS_PER_ROW = 4

PRIOR_CHOICES: list[tuple[str, str]] = [
    ("gmm (推奨: 新規話者バランス)", "gmm"),
    ("knn_mixup_flow (高一貫性)", "knn_mixup_flow"),
    ("flow_smooth050", "flow_smooth050"),
    ("flow_smooth020", "flow_smooth020"),
]

DEFAULT_TEXT = "こんにちは。今日も一日、よろしくお願いいたします。"

TEXT_PRESETS: list[tuple[str, str]] = [
    ("挨拶", "こんにちは。今日も一日、よろしくお願いいたします。"),
    (
        "物語ナレーション",
        "深い森の奥、霧に包まれた古い時計塔が、今日も静かに時を刻み続けています。",
    ),
    (
        "ニュース・解説",
        "明日の関東地方は朝から晴れ間が広がり、日中は過ごしやすい陽気となる見込みです。",
    ),
    (
        "元気なセリフ",
        "やったー！ついに完成したよ！ねえねえ、早くみんなにも見せてあげようよ！",
    ),
    (
        "驚き・ツッコミ",
        "えっ、本当にそんなこと言ったの？ちょっと待って、信じられないんだけど！",
    ),
    (
        "シリアス",
        "迷っている暇はない。たとえどんな結末が待っていようと、この手で切り開くだけだ。",
    ),
    (
        "優しいセリフ",
        "お疲れさま。今日はすごく頑張ったんだね。無理しすぎないで、少しだけ休もう？",
    ),
    (
        "ミステリアス",
        "……しっ、静かに。誰かが近づいてくる足音が聞こえない？……こっちに来て。",
    ),
]

CAPTION_PRESETS: list[tuple[str, str]] = [
    ("なし", ""),
    ("落ち着いた低いトーンでゆっくり話す", "落ち着いた低いトーンでゆっくり話す"),
    ("明るく元気いっぱいに楽しそうに話す", "明るく元気いっぱいに楽しそうに話す"),
    ("ささやくように優しく話す", "ささやくように優しく話す"),
    ("真剣な口調でハキハキと話す", "真剣な口調でハキハキと話す"),
]

DEFAULT_FAVORITE_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "sref_seed": 9001,
        "prior": "gmm",
        "temperature": 1.0,
        "note": "低音男性 (F0 ~109Hz)",
    },
    {
        "sref_seed": 123,
        "prior": "gmm",
        "temperature": 1.0,
        "note": "超新規・低音男性 (F0 ~121Hz)",
    },
    {
        "sref_seed": 1337,
        "prior": "gmm",
        "temperature": 1.0,
        "note": "バランス中音 (F0 ~225Hz)",
    },
    {
        "sref_seed": 777,
        "prior": "gmm",
        "temperature": 1.0,
        "note": "高音女性 (F0 ~329Hz)",
    },
    {
        "sref_seed": 12345,
        "prior": "gmm",
        "temperature": 1.0,
        "note": "デモ標準シード",
    },
)

F0_BAND_LABELS: dict[str, str] = {
    "<160Hz": "<160Hz (低音)",
    "160-220Hz": "160-220Hz (中低音)",
    "220-280Hz": "220-280Hz (中高音)",
    ">280Hz": ">280Hz (高音)",
}

CUSTOM_CSS = (
    EMOJI_PALETTE_CSS
    + """
.sref-card {
    border: 1px solid var(--border-color-primary);
    border-radius: 8px;
    padding: 8px;
}
"""
)

_FAVORITES_LOCK = threading.RLock()


def generate_random_sref_seed() -> int:
    """Return a uniform random integer seed in [0, 999_999_999]."""
    return secrets.randbelow(MAX_SREF_SEED + 1)


def resolve_gen_seed(gen_seed: int | float | None) -> int:
    """Resolve diffusion noise seed; negative or None picks a fresh random seed."""
    if gen_seed is None or int(gen_seed) < 0:
        return secrets.randbelow(MAX_SREF_SEED + 1)
    return int(gen_seed)


def coerce_int(value: Any, label: str, *, default: int | None = None) -> int:
    """Convert a UI input value to int with a clear validation error."""
    if value is None or str(value).strip() == "":
        if default is not None:
            return int(default)
        raise ValueError(f"{label} は整数で入力してください。")
    try:
        return int(round(float(value))) if isinstance(value, float) else int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} は整数で入力してください (入力値: {value!r})。") from exc


def coerce_float(value: Any, label: str, *, default: float | None = None) -> float:
    """Convert a UI input value to float with a clear validation error."""
    if value is None or str(value).strip() == "":
        if default is not None:
            return float(default)
        raise ValueError(f"{label} は数値で入力してください。")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} は数値で入力してください (入力値: {value!r})。") from exc


def classify_f0_band(f0_hz: float | None) -> str:
    """Map median F0 (Hz) to the standardized exp/003 4-band label."""
    if f0_hz is None or not math.isfinite(float(f0_hz)):
        return "測定不能"
    val = float(f0_hz)
    for band_name, lo, hi in F0_BANDS:
        if lo <= val < hi:
            return F0_BAND_LABELS.get(band_name, band_name)
    return F0_BAND_LABELS.get(">280Hz", ">280Hz")


def format_f0_summary(f0_hz: float | None) -> str:
    """Format estimated F0 Hz and band label for display."""
    if f0_hz is None or not math.isfinite(float(f0_hz)):
        return "N/A (測定不能)"
    return f"{float(f0_hz):.1f} Hz [{classify_f0_band(f0_hz)}]"


def build_gacha_seeds(
    count: int,
    mode: str = "random",
    start_seed: int | None = None,
    *,
    rng: random.Random | None = None,
) -> list[int]:
    """Generate `count` seeds (2..12) in random or sequential mode."""
    n = max(2, min(MAX_GACHA_SLOTS, int(count)))
    mode_norm = str(mode).strip().lower()
    if mode_norm in {"sequential", "seq", "連番"}:
        base = 100000 if start_seed is None else max(0, int(start_seed))
        return [(base + i) % (MAX_SREF_SEED + 1) for i in range(n)]

    seeds: list[int] = []
    seen: set[int] = set()
    while len(seeds) < n:
        cand = rng.randint(0, MAX_SREF_SEED) if rng is not None else generate_random_sref_seed()
        if cand not in seen:
            seen.add(cand)
            seeds.append(cand)
    return seeds


def build_blend_items(
    seed_a: int,
    seed_b: int,
    alpha: float,
    seed_c: int | None = None,
    weight_c: float = 0.0,
) -> list[tuple[int, float]]:
    """Build non-zero `(seed, weight)` tuples from A, B, alpha, and optional C."""
    a = max(0.0, min(1.0, float(alpha)))
    w_a = 1.0 - a
    w_b = a
    w_c = max(0.0, float(weight_c))

    items: list[tuple[int, float]] = []
    if w_a > 1e-9:
        items.append((int(seed_a), round(w_a, 6)))
    if w_b > 1e-9:
        items.append((int(seed_b), round(w_b, 6)))
    if seed_c is not None and w_c > 1e-9:
        items.append((int(seed_c), round(w_c, 6)))

    if not items:
        raise ValueError("ブレンド重みの合計が 0 です。")
    return items


def format_blend_description(blend_items: list[tuple[int, float]]) -> str:
    """Format normalized blend percentages for display."""
    total = sum(w for _, w in blend_items)
    parts = [f"Seed {seed}: {100.0 * w / total:.1f}%" for seed, w in blend_items]
    return " / ".join(parts)


def make_favorite_id(sref_seed: int, prior: str, temperature: float) -> str:
    """Create canonical unique ID for a `(seed, prior, temperature)` favorite."""
    return f"{int(sref_seed)}|{str(prior).strip()}|{round(float(temperature), 4):.4f}"


def _normalize_favorite_entry(raw: dict[str, Any]) -> dict[str, Any]:
    seed = int(raw["sref_seed"])
    prior = str(raw.get("prior", "gmm")).strip()
    if prior not in PRIOR_FILE_MAP:
        prior = "gmm"
    temp = round(float(raw.get("temperature", 1.0)), 4)
    note = str(raw.get("note", "")).strip()
    updated_at = str(raw.get("updated_at", "")).strip() or datetime.now().isoformat(
        timespec="seconds"
    )
    return {
        "id": make_favorite_id(seed, prior, temp),
        "sref_seed": seed,
        "prior": prior,
        "temperature": temp,
        "note": note,
        "updated_at": updated_at,
    }


def _default_favorites_list() -> list[dict[str, Any]]:
    now = datetime.now().isoformat(timespec="seconds")
    return [
        _normalize_favorite_entry({**item, "updated_at": now})
        for item in DEFAULT_FAVORITE_PRESETS
    ]


def save_favorites(items: list[dict[str, Any]], path: Path | None = None) -> Path:
    """Persist favorite sref entries to JSON atomically."""
    target = FAVORITES_PATH if path is None else Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    normalized = [_normalize_favorite_entry(item) for item in items]
    tmp_path = target.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(normalized, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(target)
    return target


def load_favorites(path: Path | None = None) -> list[dict[str, Any]]:
    """Load favorites from JSON, seeding verified exp/003 presets on first run."""
    target = FAVORITES_PATH if path is None else Path(path)
    with _FAVORITES_LOCK:
        if not target.is_file():
            defaults = _default_favorites_list()
            save_favorites(defaults, target)
            return defaults
        raw_text = target.read_text(encoding="utf-8").strip()
        if not raw_text:
            return []
        data = json.loads(raw_text)
        if not isinstance(data, list):
            raise ValueError(f"Invalid favorites JSON structure in {target}")
        return [_normalize_favorite_entry(item) for item in data]


def upsert_favorite(
    sref_seed: int,
    prior: str,
    temperature: float,
    note: str = "",
    *,
    path: Path | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Insert or update an existing favorite entry keyed by `(seed, prior, temperature)`."""
    target = FAVORITES_PATH if path is None else Path(path)
    entry = _normalize_favorite_entry(
        {
            "sref_seed": int(sref_seed),
            "prior": str(prior),
            "temperature": float(temperature),
            "note": str(note or "").strip(),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    with _FAVORITES_LOCK:
        items = load_favorites(target)
        updated = False
        for idx, existing in enumerate(items):
            if existing["id"] == entry["id"]:
                items[idx] = entry
                updated = True
                break
        if not updated:
            items.insert(0, entry)
        save_favorites(items, target)
    return items, entry["id"]


def delete_favorite(fav_id: str, *, path: Path | None = None) -> list[dict[str, Any]]:
    """Delete a favorite entry by its canonical ID."""
    target = FAVORITES_PATH if path is None else Path(path)
    with _FAVORITES_LOCK:
        items = load_favorites(target)
        remaining = [item for item in items if item["id"] != str(fav_id)]
        save_favorites(remaining, target)
    return remaining


def find_favorite(items: list[dict[str, Any]], fav_id: str | None) -> dict[str, Any] | None:
    """Find a favorite entry by ID."""
    if not fav_id:
        return None
    for item in items:
        if item["id"] == str(fav_id):
            return item
    return None


def favorite_dropdown_choices(items: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Build `(display_label, id)` choices for Gradio Dropdown."""
    choices: list[tuple[str, str]] = []
    for item in items:
        note = f" - {item['note']}" if item.get("note") else ""
        label = f"⭐ {item['sref_seed']} | {item['prior']} (T={item['temperature']:.2f}){note}"
        choices.append((label, item["id"]))
    return choices


def _model_precision_for_device(device: str) -> str:
    dev = torch.device(device)
    return "bf16" if dev.type in ("cuda", "xpu") else "fp32"


class SrefRuntimeManager:
    """Thread-safe cache for frozen Irodori-TTS, CanonicalSpeakerBottleneck, and Priors."""

    def __init__(self, outputs_dir: Path = OUTPUTS_WEBUI_DIR) -> None:
        self._cache_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self.outputs_dir = Path(outputs_dir)
        self._tts_key: tuple[str, str, str] | None = None
        self._tts_runtime: LoadedTTSRuntime | None = None
        self._bottleneck_key: tuple[str, str] | None = None
        self._bottleneck: CanonicalSpeakerBottleneck | None = None
        self._priors: dict[tuple[str, str, str], BaseSrefPrior] = {}

    @staticmethod
    def resolve_paths(
        decoder_ckpt: str | Path | None = None,
        priors_dir: str | Path | None = None,
    ) -> tuple[Path, Path]:
        dec_arg = None if decoder_ckpt is None or str(decoder_ckpt).strip() == "" else Path(str(decoder_ckpt).strip())
        dec_path = resolve_decoder_ckpt(dec_arg)
        pr_dir = (
            DEFAULT_PRIORS_DIR
            if priors_dir is None or str(priors_dir).strip() == ""
            else Path(str(priors_dir).strip())
        )
        return dec_path, pr_dir

    def get_tts_runtime(self, device: str) -> tuple[LoadedTTSRuntime, bool]:
        dev_str = str(torch.device(device))
        model_prec = _model_precision_for_device(dev_str)
        codec_prec = "fp32"
        key = (dev_str, model_prec, codec_prec)
        with self._cache_lock:
            if self._tts_runtime is not None and self._tts_key == key:
                return self._tts_runtime, False
            self._tts_runtime = None
            runtime = load_tts_runtime(
                device=dev_str,
                model_precision=model_prec,
                codec_precision=codec_prec,
            )
            self._tts_runtime = runtime
            self._tts_key = key
            return runtime, True

    def get_bottleneck(
        self,
        decoder_ckpt: str | Path | None,
        device: str,
    ) -> tuple[CanonicalSpeakerBottleneck, Path, bool]:
        dec_path, _ = self.resolve_paths(decoder_ckpt, None)
        if not dec_path.is_file():
            raise FileNotFoundError(f"Decoder checkpoint not found: {dec_path}")
        dev_str = str(torch.device(device))
        key = (str(dec_path.resolve()), dev_str)
        with self._cache_lock:
            if self._bottleneck is not None and self._bottleneck_key == key:
                return self._bottleneck, dec_path, False
            bottleneck, _, _ = CanonicalSpeakerBottleneck.load_checkpoint(dec_path, device=dev_str)
            bottleneck.eval()
            bottleneck.requires_grad_(False)
            self._bottleneck = bottleneck
            self._bottleneck_key = key
            return bottleneck, dec_path, True

    def get_prior(
        self,
        prior_name: str,
        priors_dir: str | Path | None,
        device: str,
    ) -> tuple[BaseSrefPrior, Path, bool]:
        _, pr_dir = self.resolve_paths(None, priors_dir)
        dev_str = str(torch.device(device))
        key = (str(prior_name), str(pr_dir.resolve()), dev_str)
        with self._cache_lock:
            if key in self._priors:
                return self._priors[key], pr_dir, False
            prior = load_prior_by_name(prior_name, priors_dir=pr_dir, device=dev_str)
            self._priors[key] = prior
            return prior, pr_dir, True

    def preload(
        self,
        *,
        decoder_ckpt: str | Path | None = None,
        priors_dir: str | Path | None = None,
        device: str | None = None,
        prior_name: str = "gmm",
    ) -> str:
        dev = default_runtime_device() if device is None else str(device)
        _, tts_reloaded = self.get_tts_runtime(dev)
        _, dec_path, bn_reloaded = self.get_bottleneck(decoder_ckpt, dev)
        _, pr_dir, pr_reloaded = self.get_prior(prior_name, priors_dir, dev)
        return (
            f"Preload 完了 (device={dev})\n"
            f"- Base TTS + DACVAE: {'loaded' if tts_reloaded else 'cached'}\n"
            f"- Bottleneck ({dec_path.name}): {'loaded' if bn_reloaded else 'cached'}\n"
            f"- Prior ({prior_name} @ {pr_dir}): {'loaded' if pr_reloaded else 'cached'}"
        )

    def describe_status(
        self,
        decoder_ckpt: str | Path | None = None,
        priors_dir: str | Path | None = None,
        device: str | None = None,
    ) -> str:
        dec_path, pr_dir = self.resolve_paths(decoder_ckpt, priors_dir)
        dev = default_runtime_device() if device is None else str(device)
        with self._cache_lock:
            tts_state = f"loaded {self._tts_key}" if self._tts_runtime is not None else "not loaded"
            bn_state = f"loaded {self._bottleneck_key}" if self._bottleneck is not None else "not loaded"
            prior_names = [k[0] for k in self._priors.keys()]
            priors_state = ", ".join(prior_names) if prior_names else "none"

        cuda_info = "CUDA unavailable"
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            alloc_gb = torch.cuda.memory_allocated(0) / (1024**3)
            res_gb = torch.cuda.memory_reserved(0) / (1024**3)
            total_gb = props.total_memory / (1024**3)
            cuda_info = f"{props.name} | VRAM alloc={alloc_gb:.2f}GB reserved={res_gb:.2f}GB / {total_gb:.2f}GB"

        return "\n".join(
            [
                f"Selected device: {dev} ({cuda_info})",
                f"Base TTS + DACVAE cache: {tts_state}",
                f"Bottleneck cache: {bn_state}",
                f"Cached priors: {priors_state}",
                f"Decoder path ({'exists' if dec_path.is_file() else 'MISSING'}): {dec_path}",
                f"Priors dir ({'exists' if pr_dir.is_dir() else 'MISSING'}): {pr_dir}",
            ]
        )

    def clear_cache(self) -> str:
        with self._cache_lock:
            self._tts_runtime = None
            self._tts_key = None
            self._bottleneck = None
            self._bottleneck_key = None
            self._priors.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return "キャッシュを解放しました (Base TTS / Bottleneck / Priors cleared)。"

    def _synthesize_with_tokens(
        self,
        *,
        runtime: LoadedTTSRuntime,
        speaker_tokens: torch.Tensor,
        text: str,
        caption: str,
        gen_seed: int,
        num_steps: int,
        cfg_scale_text: float,
        cfg_scale_speaker: float,
        cfg_scale_caption: float,
        duration_scale: float,
        max_seconds: float,
        t_schedule_mode: str,
        sway_coeff: float,
        out_path: Path,
    ) -> dict[str, Any]:
        cap_str = "" if caption is None else str(caption).strip()
        eff_cfg_cap = float(cfg_scale_caption) if cap_str else 0.0
        t0 = time.perf_counter()
        audio, info = synthesize_with_info(
            runtime.model,
            runtime.tokenizer,
            runtime.codec,
            speaker_tokens.to(device=runtime.device, dtype=runtime.model.dtype),
            text,
            caption=cap_str,
            caption_tokenizer=runtime.caption_tokenizer,
            seed=int(gen_seed),
            num_steps=int(num_steps),
            cfg_scale_text=float(cfg_scale_text),
            cfg_scale_speaker=float(cfg_scale_speaker),
            cfg_scale_caption=eff_cfg_cap,
            cfg_guidance_mode="independent",
            duration_scale=float(duration_scale),
            max_seconds=float(max_seconds),
            t_schedule_mode=str(t_schedule_mode),
            sway_coeff=float(sway_coeff),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        wav_tensor = audio.unsqueeze(0) if audio.ndim == 1 else audio
        saved_path = save_wav(out_path, wav_tensor, int(runtime.codec.sample_rate))
        health = compute_audio_health_and_f0(saved_path, text)
        f0_hz = float(health["f0_median_hz"])
        return {
            "wav_path": str(saved_path.resolve()),
            "duration_sec": float(health["duration_sec"]),
            "f0_hz": f0_hz,
            "f0_band": classify_f0_band(f0_hz),
            "f0_display": format_f0_summary(f0_hz),
            "healthy": bool(health["healthy"]),
            "failures": list(health["failures"]),
            "elapsed_ms": round(elapsed_ms, 1),
            "used_gen_seed": int(gen_seed),
            "info": info,
        }

    def synthesize_seed(
        self,
        *,
        sref_seed: int,
        text: str,
        caption: str = "",
        prior_name: str = "gmm",
        temperature: float = 1.0,
        gen_seed: int | None = 42,
        num_steps: int = 32,
        cfg_scale_text: float = 3.0,
        cfg_scale_speaker: float = 5.0,
        cfg_scale_caption: float = 3.0,
        duration_scale: float = 1.0,
        max_seconds: float = 15.0,
        t_schedule_mode: str = "linear",
        sway_coeff: float = -1.0,
        decoder_ckpt: str | Path | None = None,
        priors_dir: str | Path | None = None,
        device: str | None = None,
        subdir: str = "single",
        filename_prefix: str | None = None,
    ) -> dict[str, Any]:
        text_str = "" if text is None else str(text).strip()
        if not text_str:
            raise ValueError("読み上げテキストを入力してください。")

        dev = default_runtime_device() if device is None else str(device)
        used_gen_seed = resolve_gen_seed(gen_seed)

        runtime, tts_reloaded = self.get_tts_runtime(dev)
        bottleneck, dec_path, bn_reloaded = self.get_bottleneck(decoder_ckpt, dev)
        prior, _, pr_reloaded = self.get_prior(prior_name, priors_dir, dev)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        prefix = filename_prefix or f"sref_{int(sref_seed)}_{prior_name}_{stamp}"
        out_path = self.outputs_dir / subdir / f"{prefix}.wav"

        with self._infer_lock:
            speaker_tokens = prior.generate(
                int(sref_seed),
                bottleneck,
                device=runtime.device,
                dtype=runtime.model.dtype,
                temperature=float(temperature),
            )
            res = self._synthesize_with_tokens(
                runtime=runtime,
                speaker_tokens=speaker_tokens,
                text=text_str,
                caption=caption,
                gen_seed=used_gen_seed,
                num_steps=num_steps,
                cfg_scale_text=cfg_scale_text,
                cfg_scale_speaker=cfg_scale_speaker,
                cfg_scale_caption=cfg_scale_caption,
                duration_scale=duration_scale,
                max_seconds=max_seconds,
                t_schedule_mode=t_schedule_mode,
                sway_coeff=sway_coeff,
                out_path=out_path,
            )

        res.update(
            {
                "sref_seed": int(sref_seed),
                "prior": prior_name,
                "temperature": float(temperature),
                "decoder_ckpt": str(dec_path),
                "reloaded": {
                    "tts": tts_reloaded,
                    "bottleneck": bn_reloaded,
                    "prior": pr_reloaded,
                },
            }
        )
        return res

    def synthesize_blend(
        self,
        *,
        blend_items: list[tuple[int, float]],
        text: str,
        caption: str = "",
        prior_name: str = "gmm",
        temperature: float = 1.0,
        gen_seed: int | None = 42,
        num_steps: int = 32,
        cfg_scale_text: float = 3.0,
        cfg_scale_speaker: float = 5.0,
        cfg_scale_caption: float = 3.0,
        duration_scale: float = 1.0,
        max_seconds: float = 15.0,
        t_schedule_mode: str = "linear",
        sway_coeff: float = -1.0,
        decoder_ckpt: str | Path | None = None,
        priors_dir: str | Path | None = None,
        device: str | None = None,
        subdir: str = "blend",
        filename_prefix: str | None = None,
    ) -> dict[str, Any]:
        text_str = "" if text is None else str(text).strip()
        if not text_str:
            raise ValueError("読み上げテキストを入力してください。")
        if not blend_items:
            raise ValueError("ブレンド対象シードが空です。")

        dev = default_runtime_device() if device is None else str(device)
        used_gen_seed = resolve_gen_seed(gen_seed)

        runtime, tts_reloaded = self.get_tts_runtime(dev)
        bottleneck, dec_path, bn_reloaded = self.get_bottleneck(decoder_ckpt, dev)
        prior, _, pr_reloaded = self.get_prior(prior_name, priors_dir, dev)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        seeds_tag = "_".join(str(s) for s, _ in blend_items)
        prefix = filename_prefix or f"blend_{seeds_tag}_{prior_name}_{stamp}"
        out_path = self.outputs_dir / subdir / f"{prefix}.wav"

        with self._infer_lock:
            speaker_tokens = prior.blend(
                blend_items,
                bottleneck,
                device=runtime.device,
                dtype=runtime.model.dtype,
                temperature=float(temperature),
            )
            res = self._synthesize_with_tokens(
                runtime=runtime,
                speaker_tokens=speaker_tokens,
                text=text_str,
                caption=caption,
                gen_seed=used_gen_seed,
                num_steps=num_steps,
                cfg_scale_text=cfg_scale_text,
                cfg_scale_speaker=cfg_scale_speaker,
                cfg_scale_caption=cfg_scale_caption,
                duration_scale=duration_scale,
                max_seconds=max_seconds,
                t_schedule_mode=t_schedule_mode,
                sway_coeff=sway_coeff,
                out_path=out_path,
            )

        res.update(
            {
                "blend_items": blend_items,
                "blend_desc": format_blend_description(blend_items),
                "prior": prior_name,
                "temperature": float(temperature),
                "decoder_ckpt": str(dec_path),
                "reloaded": {
                    "tts": tts_reloaded,
                    "bottleneck": bn_reloaded,
                    "prior": pr_reloaded,
                },
            }
        )
        return res


RUNTIME_MANAGER = SrefRuntimeManager()


def _format_single_summary(res: dict[str, Any]) -> str:
    reloaded = res.get("reloaded", {})
    cache_tag = "初回ロードあり" if any(reloaded.values()) else "キャッシュ再利用 (高速)"
    health_tag = "OK" if res["healthy"] else f"WARN ({', '.join(res['failures'])})"
    return "\n".join(
        [
            f"Sref Seed: {res['sref_seed']} | Prior: {res['prior']} (T={res['temperature']:.2f})",
            f"推定 F0 / 帯域: {res['f0_display']}",
            f"音声長: {res['duration_sec']:.2f} s | 推論時間: {res['elapsed_ms']:.1f} ms | 品質: {health_tag}",
            f"生成ノイズシード (gen_seed): {res['used_gen_seed']} | ランタイム: {cache_tag}",
            f"保存パス: {res['wav_path']}",
        ]
    )


def handle_random_seed() -> int:
    return generate_random_sref_seed()


def handle_check_runtime(decoder_ckpt: str, priors_dir: str, device: str) -> str:
    return RUNTIME_MANAGER.describe_status(
        decoder_ckpt=decoder_ckpt,
        priors_dir=priors_dir,
        device=device,
    )


def handle_load_runtime(
    decoder_ckpt: str, priors_dir: str, device: str, prior_name: str
) -> str:
    try:
        return RUNTIME_MANAGER.preload(
            decoder_ckpt=decoder_ckpt,
            priors_dir=priors_dir,
            device=device,
            prior_name=prior_name,
        )
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def handle_clear_cache() -> str:
    return RUNTIME_MANAGER.clear_cache()


def handle_save_favorite(
    sref_seed: Any,
    prior_name: str,
    temperature: float,
    note: str,
) -> tuple[gr.Dropdown, str]:
    seed_val = coerce_int(sref_seed, "Sref Seed", default=12345)
    items, fav_id = upsert_favorite(
        seed_val,
        prior_name,
        float(temperature),
        note=note,
    )
    choices = favorite_dropdown_choices(items)
    return (
        gr.Dropdown(choices=choices, value=fav_id),
        f"⭐ 保存しました: Seed {seed_val} ({prior_name}, T={float(temperature):.2f})",
    )


def handle_load_favorite(fav_id: str | None) -> tuple[Any, Any, Any, Any, str]:
    if not fav_id:
        return gr.update(), gr.update(), gr.update(), gr.update(), "お気に入りが選択されていません。"
    items = load_favorites()
    found = find_favorite(items, fav_id)
    if found is None:
        return gr.update(), gr.update(), gr.update(), gr.update(), "選択されたお気に入りが見つかりません。"
    return (
        found["sref_seed"],
        found["prior"],
        found["temperature"],
        found.get("note", ""),
        f"📌 呼び出しました: Seed {found['sref_seed']} ({found['prior']}, T={found['temperature']:.2f})",
    )


def handle_delete_favorite(fav_id: str | None) -> tuple[gr.Dropdown, str]:
    if not fav_id:
        items = load_favorites()
        choices = favorite_dropdown_choices(items)
        return gr.Dropdown(choices=choices, value=choices[0][1] if choices else None), "削除対象を選択してください。"
    items = delete_favorite(fav_id)
    choices = favorite_dropdown_choices(items)
    next_val = choices[0][1] if choices else None
    return gr.Dropdown(choices=choices, value=next_val), "🗑️ 選択中のお気に入りを削除しました。"


def handle_generate_single(
    sref_seed: Any,
    prior_name: str,
    temperature: float,
    text: str,
    caption: str,
    gen_seed: Any,
    num_steps: float,
    cfg_scale_text: float,
    cfg_scale_speaker: float,
    cfg_scale_caption: float,
    duration_scale: float,
    max_seconds: float,
    t_schedule_mode: str,
    sway_coeff: float,
    decoder_ckpt: str,
    priors_dir: str,
    device: str,
) -> tuple[str, str]:
    try:
        seed_val = coerce_int(sref_seed, "Sref Seed")
        gen_seed_val = coerce_int(gen_seed, "gen_seed", default=42)
        res = RUNTIME_MANAGER.synthesize_seed(
            sref_seed=seed_val,
            text=text,
            caption=caption,
            prior_name=prior_name,
            temperature=float(temperature),
            gen_seed=gen_seed_val,
            num_steps=int(num_steps),
            cfg_scale_text=float(cfg_scale_text),
            cfg_scale_speaker=float(cfg_scale_speaker),
            cfg_scale_caption=float(cfg_scale_caption),
            duration_scale=float(duration_scale),
            max_seconds=float(max_seconds),
            t_schedule_mode=str(t_schedule_mode),
            sway_coeff=float(sway_coeff),
            decoder_ckpt=decoder_ckpt,
            priors_dir=priors_dir,
            device=device,
            subdir="single",
        )
        return res["wav_path"], _format_single_summary(res)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def handle_run_gacha(
    text: str,
    caption: str,
    prior_name: str,
    temperature: float,
    count: float,
    mode: str,
    start_seed: Any,
    num_steps: float,
    gen_seed: Any,
    cfg_scale_text: float,
    cfg_scale_speaker: float,
    cfg_scale_caption: float,
    decoder_ckpt: str,
    priors_dir: str,
    device: str,
) -> tuple[Any, ...]:
    try:
        n_slots = max(2, min(MAX_GACHA_SLOTS, int(count)))
        start_val = coerce_int(start_seed, "開始シード", default=100000)
        gen_seed_val = coerce_int(gen_seed, "gen_seed", default=42)
        seeds = build_gacha_seeds(n_slots, mode=mode, start_seed=start_val)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        slot_col_updates: list[Any] = []
        slot_audio_updates: list[Any] = []
        slot_seed_states: list[int | None] = []
        seed_choices: list[tuple[str, int]] = []
        total_ms = 0.0

        for idx, sref_seed in enumerate(seeds):
            res = RUNTIME_MANAGER.synthesize_seed(
                sref_seed=sref_seed,
                text=text,
                caption=caption,
                prior_name=prior_name,
                temperature=float(temperature),
                gen_seed=gen_seed_val,
                num_steps=int(num_steps),
                cfg_scale_text=float(cfg_scale_text),
                cfg_scale_speaker=float(cfg_scale_speaker),
                cfg_scale_caption=float(cfg_scale_caption),
                decoder_ckpt=decoder_ckpt,
                priors_dir=priors_dir,
                device=device,
                subdir="gacha",
                filename_prefix=f"gacha_{stamp}_{idx:02d}_seed{sref_seed}",
            )
            total_ms += float(res["elapsed_ms"])
            f0_short = f"{res['f0_hz']:.1f} Hz" if math.isfinite(res["f0_hz"]) else "N/A"
            label = f"Seed #{sref_seed} | F0 {f0_short} ({res['f0_band']}) | {res['duration_sec']:.2f}s"
            slot_col_updates.append(gr.update(visible=True))
            slot_audio_updates.append(gr.update(value=res["wav_path"], label=label))
            slot_seed_states.append(int(sref_seed))
            seed_choices.append((f"#{sref_seed} (F0 {f0_short})", int(sref_seed)))

        for idx in range(len(seeds), MAX_GACHA_SLOTS):
            slot_col_updates.append(gr.update(visible=False))
            slot_audio_updates.append(gr.update(value=None, label=f"スロット {idx + 1}"))
            slot_seed_states.append(None)

        status_text = (
            f"🎲 {len(seeds)} シードを生成しました (Prior={prior_name}, T={float(temperature):.2f}, "
            f"合計 {total_ms / 1000.0:.2f}s)\n"
            f"生成シード: {', '.join(str(s) for s in seeds)}"
        )
        dd_update = gr.Dropdown(
            choices=seed_choices,
            value=seed_choices[0][1] if seed_choices else None,
        )
        return (
            *slot_col_updates,
            *slot_audio_updates,
            *slot_seed_states,
            dd_update,
            status_text,
        )
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def handle_adopt_seed(
    seed_val: int | None,
    prior_name: str,
    temperature: float,
) -> tuple[Any, Any, Any, str]:
    if seed_val is None:
        return gr.update(), gr.update(), gr.update(), "先にガチャを実行するかシードを選択してください。"
    seed_int = int(seed_val)
    return (
        seed_int,
        prior_name,
        float(temperature),
        f"✅ Seed #{seed_int} ({prior_name}, T={float(temperature):.2f}) を「Sref 音声合成」タブに送りました。",
    )


def handle_save_gacha_favorite(
    seed_val: int | None,
    prior_name: str,
    temperature: float,
    note: str,
) -> tuple[gr.Dropdown, str]:
    if seed_val is None:
        raise gr.Error("先にお気に入りに保存するシードを選択してください。")
    seed_int = int(seed_val)
    items, fav_id = upsert_favorite(seed_int, prior_name, float(temperature), note=note)
    choices = favorite_dropdown_choices(items)
    return (
        gr.Dropdown(choices=choices, value=fav_id),
        f"⭐ Seed #{seed_int} ({prior_name}, T={float(temperature):.2f}) をお気に入りに保存しました。",
    )


def handle_blend_single(
    seed_a: Any,
    seed_b: Any,
    alpha: float,
    seed_c: Any,
    weight_c: float,
    prior_name: str,
    temperature: float,
    num_steps: float,
    gen_seed: Any,
    text: str,
    caption: str,
    decoder_ckpt: str,
    priors_dir: str,
    device: str,
) -> tuple[Any, Any, Any, str]:
    try:
        a_val = coerce_int(seed_a, "Seed A")
        b_val = coerce_int(seed_b, "Seed B")
        c_val = coerce_int(seed_c, "Seed C", default=0) if float(weight_c) > 1e-9 else None
        gen_seed_val = coerce_int(gen_seed, "gen_seed", default=42)
        blend_items = build_blend_items(a_val, b_val, float(alpha), c_val, float(weight_c))
        res = RUNTIME_MANAGER.synthesize_blend(
            blend_items=blend_items,
            text=text,
            caption=caption,
            prior_name=prior_name,
            temperature=float(temperature),
            gen_seed=gen_seed_val,
            num_steps=int(num_steps),
            decoder_ckpt=decoder_ckpt,
            priors_dir=priors_dir,
            device=device,
            subdir="blend",
        )
        blend_label = f"🎛️ Blend | F0 {res['f0_display']} | {res['duration_sec']:.2f}s"
        summary = "\n".join(
            [
                f"構成: {res['blend_desc']}",
                f"Prior: {res['prior']} (T={res['temperature']:.2f}) | gen_seed={res['used_gen_seed']}",
                f"Blend 推定 F0: {res['f0_display']} | 長さ: {res['duration_sec']:.2f}s | 推論: {res['elapsed_ms']:.1f}ms",
                f"保存パス: {res['wav_path']}",
            ]
        )
        return (
            gr.update(value=None, label=f"Seed A (#{a_val}) 単独 [3点比較で生成]"),
            gr.update(value=res["wav_path"], label=blend_label),
            gr.update(value=None, label=f"Seed B (#{b_val}) 単独 [3点比較で生成]"),
            summary,
        )
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def handle_blend_compare(
    seed_a: Any,
    seed_b: Any,
    alpha: float,
    seed_c: Any,
    weight_c: float,
    prior_name: str,
    temperature: float,
    num_steps: float,
    gen_seed: Any,
    text: str,
    caption: str,
    decoder_ckpt: str,
    priors_dir: str,
    device: str,
) -> tuple[Any, Any, Any, str]:
    try:
        a_val = coerce_int(seed_a, "Seed A")
        b_val = coerce_int(seed_b, "Seed B")
        c_val = coerce_int(seed_c, "Seed C", default=0) if float(weight_c) > 1e-9 else None
        gen_seed_val = resolve_gen_seed(coerce_int(gen_seed, "gen_seed", default=42))
        blend_items = build_blend_items(a_val, b_val, float(alpha), c_val, float(weight_c))
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        res_a = RUNTIME_MANAGER.synthesize_seed(
            sref_seed=a_val,
            text=text,
            caption=caption,
            prior_name=prior_name,
            temperature=float(temperature),
            gen_seed=gen_seed_val,
            num_steps=int(num_steps),
            decoder_ckpt=decoder_ckpt,
            priors_dir=priors_dir,
            device=device,
            subdir="blend",
            filename_prefix=f"cmp_{stamp}_A_seed{a_val}",
        )
        res_mix = RUNTIME_MANAGER.synthesize_blend(
            blend_items=blend_items,
            text=text,
            caption=caption,
            prior_name=prior_name,
            temperature=float(temperature),
            gen_seed=gen_seed_val,
            num_steps=int(num_steps),
            decoder_ckpt=decoder_ckpt,
            priors_dir=priors_dir,
            device=device,
            subdir="blend",
            filename_prefix=f"cmp_{stamp}_MIX",
        )
        res_b = RUNTIME_MANAGER.synthesize_seed(
            sref_seed=b_val,
            text=text,
            caption=caption,
            prior_name=prior_name,
            temperature=float(temperature),
            gen_seed=gen_seed_val,
            num_steps=int(num_steps),
            decoder_ckpt=decoder_ckpt,
            priors_dir=priors_dir,
            device=device,
            subdir="blend",
            filename_prefix=f"cmp_{stamp}_B_seed{b_val}",
        )

        label_a = f"Seed A (#{a_val}) | {res_a['f0_display']} | {res_a['duration_sec']:.2f}s"
        label_mix = f"🎛️ Blend | {res_mix['f0_display']} | {res_mix['duration_sec']:.2f}s"
        label_b = f"Seed B (#{b_val}) | {res_b['f0_display']} | {res_b['duration_sec']:.2f}s"

        summary = "\n".join(
            [
                f"ブレンド構成: {res_mix['blend_desc']} | Prior={prior_name} (T={float(temperature):.2f}) | gen_seed={gen_seed_val}",
                f"Seed A (#{a_val}): F0 {res_a['f0_display']}, {res_a['duration_sec']:.2f}s ({res_a['elapsed_ms']:.1f}ms)",
                f"Blend:           F0 {res_mix['f0_display']}, {res_mix['duration_sec']:.2f}s ({res_mix['elapsed_ms']:.1f}ms)",
                f"Seed B (#{b_val}): F0 {res_b['f0_display']}, {res_b['duration_sec']:.2f}s ({res_b['elapsed_ms']:.1f}ms)",
            ]
        )
        return (
            gr.update(value=res_a["wav_path"], label=label_a),
            gr.update(value=res_mix["wav_path"], label=label_mix),
            gr.update(value=res_b["wav_path"], label=label_b),
            summary,
        )
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def _build_text_preset_buttons(target_box: gr.Textbox) -> None:
    """Render compact preset buttons that populate a reading-text Textbox."""
    half = (len(TEXT_PRESETS) + 1) // 2
    for chunk in (TEXT_PRESETS[:half], TEXT_PRESETS[half:]):
        if not chunk:
            continue
        with gr.Row():
            for preset_label, preset_text in chunk:
                btn = gr.Button(f"📝 {preset_label}", size="sm")
                btn.click(
                    lambda v=preset_text: v,
                    outputs=[target_box],
                )


def build_ui(
    *,
    default_decoder_ckpt: str | None = None,
    default_priors_dir: str | None = None,
    default_device: str | None = None,
) -> gr.Blocks:
    dec_default = str(resolve_decoder_ckpt(Path(default_decoder_ckpt) if default_decoder_ckpt else None))
    priors_default = str(Path(default_priors_dir) if default_priors_dir else DEFAULT_PRIORS_DIR)
    device_choices = list_available_runtime_devices()
    dev_default = default_device if default_device in device_choices else default_runtime_device()

    initial_favs = load_favorites()
    initial_fav_choices = favorite_dropdown_choices(initial_favs)
    initial_fav_value = initial_fav_choices[0][1] if initial_fav_choices else None

    with gr.Blocks(title="Irodori-TTS Sref Studio") as demo:
        gr.Markdown("# 🎨 Irodori-TTS Sref Studio")
        gr.Markdown(
            "凍結 `Irodori-TTS-v4.1-Small` + 64次元話者ボトルネック (`CanonicalSpeakerBottleneck`) + "
            "F0バランス Stage 2 Prior により、参照音声なしでシード値から多様な日本語音声を生成できます。"
        )

        with gr.Accordion("⚙️ モデル・ランタイム設定", open=False):
            with gr.Row():
                decoder_ckpt_box = gr.Textbox(
                    label="Decoder Checkpoint Path",
                    value=dec_default,
                    scale=3,
                )
                priors_dir_box = gr.Textbox(
                    label="Priors Directory",
                    value=priors_default,
                    scale=2,
                )
                device_dd = gr.Dropdown(
                    label="Device",
                    choices=device_choices,
                    value=dev_default,
                    scale=1,
                )
            with gr.Row():
                check_runtime_btn = gr.Button("Check Runtime (状態確認)")
                load_runtime_btn = gr.Button("Load Runtime (事前ロード)")
                clear_cache_btn = gr.Button("Clear Cache (キャッシュ解放)")
            runtime_status_box = gr.Textbox(
                label="ランタイム状態",
                value=RUNTIME_MANAGER.describe_status(
                    decoder_ckpt=dec_default,
                    priors_dir=priors_default,
                    device=dev_default,
                ),
                lines=6,
                interactive=False,
            )

        with gr.Tabs():
            # ================================================================
            # Tab 1: Sref 音声合成（メイン）
            # ================================================================
            with gr.Tab("🎙️ Sref 音声合成"):
                with gr.Row():
                    with gr.Column(scale=3):
                        with gr.Row():
                            sref_seed_num = gr.Number(
                                label="Sref Seed",
                                precision=0,
                                value=12345,
                                minimum=0,
                                maximum=MAX_SREF_SEED,
                                scale=3,
                            )
                            random_seed_btn = gr.Button("🎲 ランダムシード", scale=1)

                        with gr.Row():
                            prior_dd = gr.Dropdown(
                                label="Prior",
                                choices=PRIOR_CHOICES,
                                value="gmm",
                                scale=2,
                            )
                            temperature_slider = gr.Slider(
                                label="Temperature",
                                minimum=0.5,
                                maximum=1.5,
                                value=1.0,
                                step=0.05,
                                scale=2,
                            )

                        with gr.Accordion("⭐ お気に入りシード管理", open=True):
                            with gr.Row():
                                fav_dropdown = gr.Dropdown(
                                    label="保存済みお気に入り",
                                    choices=initial_fav_choices,
                                    value=initial_fav_value,
                                    scale=4,
                                )
                                fav_load_btn = gr.Button("呼び出し", scale=1)
                                fav_delete_btn = gr.Button("削除", scale=1)
                            with gr.Row():
                                fav_note_box = gr.Textbox(
                                    label="メモ",
                                    placeholder="例: 渋い低音男性",
                                    scale=3,
                                )
                                fav_save_btn = gr.Button("⭐ 現在設定を保存", scale=1)
                            fav_status_md = gr.Markdown("💡 初期プリセットからお気に入りを選んで「呼び出し」ですぐ試せます。")

                        main_text_box = gr.Textbox(
                            label="読み上げテキスト",
                            lines=4,
                            value=DEFAULT_TEXT,
                            elem_id="irodori-sref-text-input",
                        )
                        _build_text_preset_buttons(main_text_box)
                        build_emoji_palette(main_text_box, open=False)

                        main_caption_box = gr.Textbox(
                            label="キャプション / スタイル指定（任意）",
                            lines=2,
                            placeholder="空欄で声質のみ、または話し方・感情を指定",
                        )
                        with gr.Row():
                            for preset_label, preset_value in CAPTION_PRESETS:
                                btn = gr.Button(preset_label, size="sm")
                                btn.click(
                                    lambda v=preset_value: v,
                                    outputs=[main_caption_box],
                                )

                        with gr.Accordion("詳細パラメータ", open=False):
                            with gr.Row():
                                gen_seed_num = gr.Number(
                                    label="生成ノイズシード (gen_seed, -1=毎回ランダム)",
                                    precision=0,
                                    value=42,
                                    minimum=-1,
                                )
                                num_steps_slider = gr.Slider(
                                    label="推論ステップ数 (num_steps)",
                                    minimum=8,
                                    maximum=64,
                                    value=32,
                                    step=1,
                                )
                            with gr.Row():
                                cfg_text_slider = gr.Slider(
                                    label="CFG Text",
                                    minimum=0.0,
                                    maximum=10.0,
                                    value=3.0,
                                    step=0.1,
                                )
                                cfg_speaker_slider = gr.Slider(
                                    label="CFG Speaker",
                                    minimum=0.0,
                                    maximum=10.0,
                                    value=5.0,
                                    step=0.1,
                                )
                                cfg_caption_slider = gr.Slider(
                                    label="CFG Caption (キャプション空時は自動 0.0)",
                                    minimum=0.0,
                                    maximum=10.0,
                                    value=3.0,
                                    step=0.1,
                                )
                            with gr.Row():
                                duration_scale_slider = gr.Slider(
                                    label="発話速度/長さ倍率 (duration_scale)",
                                    minimum=0.5,
                                    maximum=1.8,
                                    value=1.0,
                                    step=0.05,
                                )
                                max_seconds_slider = gr.Slider(
                                    label="最大秒数 (max_seconds)",
                                    minimum=3.0,
                                    maximum=30.0,
                                    value=15.0,
                                    step=0.5,
                                )
                            with gr.Row():
                                t_schedule_dd = gr.Dropdown(
                                    label="スケジュール (t_schedule_mode)",
                                    choices=["linear", "sway"],
                                    value="linear",
                                )
                                sway_coeff_slider = gr.Slider(
                                    label="sway_coeff",
                                    minimum=-1.0,
                                    maximum=1.5,
                                    value=-1.0,
                                    step=0.1,
                                    interactive=False,
                                )

                    with gr.Column(scale=2):
                        main_generate_btn = gr.Button("🎙️ 音声を生成", variant="primary", size="lg")
                        main_audio_out = gr.Audio(
                            label="生成音声 (48kHz)",
                            type="filepath",
                            interactive=False,
                        )
                        main_summary_out = gr.Textbox(
                            label="結果サマリ",
                            lines=9,
                            interactive=False,
                        )

            # ================================================================
            # Tab 2: 🎲 シードガチャ（複数シード一括探索）
            # ================================================================
            with gr.Tab("🎲 シードガチャ"):
                with gr.Row():
                    with gr.Column(scale=3):
                        gacha_text_box = gr.Textbox(
                            label="読み上げテキスト",
                            lines=3,
                            value=DEFAULT_TEXT,
                            elem_id="irodori-sref-gacha-text-input",
                        )
                        _build_text_preset_buttons(gacha_text_box)
                        gacha_caption_box = gr.Textbox(
                            label="キャプション（任意）",
                            lines=1,
                            placeholder="空欄で声質のみ",
                        )
                    with gr.Column(scale=2):
                        with gr.Row():
                            gacha_prior_dd = gr.Dropdown(
                                label="Prior",
                                choices=PRIOR_CHOICES,
                                value="gmm",
                            )
                            gacha_temp_slider = gr.Slider(
                                label="Temperature",
                                minimum=0.5,
                                maximum=1.5,
                                value=1.0,
                                step=0.05,
                            )
                        with gr.Row():
                            gacha_count_slider = gr.Slider(
                                label="生成個数",
                                minimum=2,
                                maximum=MAX_GACHA_SLOTS,
                                value=4,
                                step=1,
                            )
                            gacha_num_steps_slider = gr.Slider(
                                label="推論ステップ数 (num_steps)",
                                minimum=8,
                                maximum=64,
                                value=24,
                                step=1,
                            )

                with gr.Row():
                    gacha_mode_radio = gr.Radio(
                        label="シード指定モード",
                        choices=[("ランダム生成", "random"), ("開始シードから連番", "sequential")],
                        value="random",
                        scale=2,
                    )
                    gacha_start_seed_num = gr.Number(
                        label="開始シード（連番時）",
                        precision=0,
                        value=100000,
                        minimum=0,
                        maximum=MAX_SREF_SEED,
                        scale=1,
                    )
                    gacha_gen_seed_num = gr.Number(
                        label="gen_seed (-1=ランダム)",
                        precision=0,
                        value=42,
                        minimum=-1,
                        scale=1,
                    )
                with gr.Accordion("ガチャ詳細 CFG 設定", open=False):
                    with gr.Row():
                        gacha_cfg_text_slider = gr.Slider(
                            label="CFG Text",
                            minimum=0.0,
                            maximum=10.0,
                            value=3.0,
                            step=0.1,
                        )
                        gacha_cfg_speaker_slider = gr.Slider(
                            label="CFG Speaker",
                            minimum=0.0,
                            maximum=10.0,
                            value=5.0,
                            step=0.1,
                        )
                        gacha_cfg_caption_slider = gr.Slider(
                            label="CFG Caption",
                            minimum=0.0,
                            maximum=10.0,
                            value=3.0,
                            step=0.1,
                        )

                gacha_run_btn = gr.Button("🎲 シードガチャを実行", variant="primary")
                gacha_status_out = gr.Textbox(
                    label="ガチャ実行結果 / 採用ステータス",
                    lines=3,
                    interactive=False,
                )

                with gr.Row():
                    gacha_selected_seed_dd = gr.Dropdown(
                        label="生成済みシード選択",
                        choices=[],
                        value=None,
                        scale=2,
                    )
                    gacha_adopt_selected_btn = gr.Button("📌 メインへ送る", scale=1)
                    gacha_fav_note_box = gr.Textbox(
                        label="お気に入りメモ",
                        placeholder="気に入った声のメモ",
                        scale=2,
                    )
                    gacha_fav_save_btn = gr.Button("⭐ お気に入り保存", scale=1)

                gacha_slot_cols: list[gr.Column] = []
                gacha_slot_audios: list[gr.Audio] = []
                gacha_slot_btns: list[gr.Button] = []
                gacha_slot_states: list[gr.State] = []

                num_gacha_rows = (MAX_GACHA_SLOTS + GACHA_COLS_PER_ROW - 1) // GACHA_COLS_PER_ROW
                for r in range(num_gacha_rows):
                    with gr.Row():
                        for c in range(GACHA_COLS_PER_ROW):
                            idx = r * GACHA_COLS_PER_ROW + c
                            if idx >= MAX_GACHA_SLOTS:
                                break
                            with gr.Column(
                                visible=(idx < 4),
                                min_width=220,
                                elem_classes=["sref-card"],
                            ) as slot_col:
                                slot_audio = gr.Audio(
                                    label=f"スロット {idx + 1}",
                                    type="filepath",
                                    interactive=False,
                                )
                                slot_btn = gr.Button("📌 このシードを採用", size="sm")
                                slot_state = gr.State(None)
                            gacha_slot_cols.append(slot_col)
                            gacha_slot_audios.append(slot_audio)
                            gacha_slot_btns.append(slot_btn)
                            gacha_slot_states.append(slot_state)

            # ================================================================
            # Tab 3: 🎛️ ボイスブレンド（2〜3 シードのミキシング）
            # ================================================================
            with gr.Tab("🎛️ ボイスブレンド"):
                with gr.Row():
                    with gr.Column():
                        with gr.Row():
                            blend_seed_a = gr.Number(
                                label="Seed A",
                                precision=0,
                                value=9001,
                                minimum=0,
                                maximum=MAX_SREF_SEED,
                                scale=3,
                            )
                            blend_rand_a_btn = gr.Button("🎲 A", scale=1)
                    with gr.Column():
                        with gr.Row():
                            blend_seed_b = gr.Number(
                                label="Seed B",
                                precision=0,
                                value=777,
                                minimum=0,
                                maximum=MAX_SREF_SEED,
                                scale=3,
                            )
                            blend_rand_b_btn = gr.Button("🎲 B", scale=1)
                    with gr.Column():
                        with gr.Row():
                            blend_seed_c = gr.Number(
                                label="Seed C (任意)",
                                precision=0,
                                value=1337,
                                minimum=0,
                                maximum=MAX_SREF_SEED,
                                scale=3,
                            )
                            blend_rand_c_btn = gr.Button("🎲 C", scale=1)

                with gr.Row():
                    blend_alpha_slider = gr.Slider(
                        label="ブレンド比率 α (0.0 = 100% A → 1.0 = 100% B)",
                        minimum=0.0,
                        maximum=1.0,
                        value=0.5,
                        step=0.05,
                        scale=2,
                    )
                    blend_weight_c_slider = gr.Slider(
                        label="Seed C 重み (0.0 = オフ)",
                        minimum=0.0,
                        maximum=1.0,
                        value=0.0,
                        step=0.05,
                        scale=1,
                    )

                with gr.Row():
                    blend_prior_dd = gr.Dropdown(
                        label="Prior",
                        choices=PRIOR_CHOICES,
                        value="gmm",
                    )
                    blend_temp_slider = gr.Slider(
                        label="Temperature",
                        minimum=0.5,
                        maximum=1.5,
                        value=1.0,
                        step=0.05,
                    )
                    blend_num_steps_slider = gr.Slider(
                        label="推論ステップ数 (num_steps)",
                        minimum=8,
                        maximum=64,
                        value=32,
                        step=1,
                    )
                    blend_gen_seed_num = gr.Number(
                        label="gen_seed (-1=ランダム)",
                        precision=0,
                        value=42,
                        minimum=-1,
                    )

                blend_text_box = gr.Textbox(
                    label="読み上げテキスト",
                    lines=3,
                    value="二つの声を滑らかにブレンドして話します。",
                )
                _build_text_preset_buttons(blend_text_box)
                blend_caption_box = gr.Textbox(
                    label="キャプション（任意）",
                    lines=1,
                    placeholder="空欄で声質のみ",
                )

                with gr.Row():
                    blend_single_btn = gr.Button("🎛️ ブレンド音声を生成", variant="primary")
                    blend_compare_btn = gr.Button("⚖️ A / Blend / B を3点比較生成")

                with gr.Row():
                    blend_audio_a = gr.Audio(
                        label="Seed A 単独",
                        type="filepath",
                        interactive=False,
                    )
                    blend_audio_mix = gr.Audio(
                        label="🎛️ Blend 音声",
                        type="filepath",
                        interactive=False,
                    )
                    blend_audio_b = gr.Audio(
                        label="Seed B 単独",
                        type="filepath",
                        interactive=False,
                    )

                blend_summary_out = gr.Textbox(
                    label="ブレンド結果サマリ",
                    lines=6,
                    interactive=False,
                )

        # ====================================================================
        # Event Bindings
        # ====================================================================
        check_runtime_btn.click(
            handle_check_runtime,
            inputs=[decoder_ckpt_box, priors_dir_box, device_dd],
            outputs=[runtime_status_box],
        )
        load_runtime_btn.click(
            handle_load_runtime,
            inputs=[decoder_ckpt_box, priors_dir_box, device_dd, prior_dd],
            outputs=[runtime_status_box],
        )
        clear_cache_btn.click(handle_clear_cache, outputs=[runtime_status_box])

        random_seed_btn.click(handle_random_seed, outputs=[sref_seed_num])
        t_schedule_dd.change(
            lambda mode: gr.update(interactive=str(mode).strip().lower() == "sway"),
            inputs=[t_schedule_dd],
            outputs=[sway_coeff_slider],
        )

        fav_save_btn.click(
            handle_save_favorite,
            inputs=[sref_seed_num, prior_dd, temperature_slider, fav_note_box],
            outputs=[fav_dropdown, fav_status_md],
        )
        fav_load_btn.click(
            handle_load_favorite,
            inputs=[fav_dropdown],
            outputs=[sref_seed_num, prior_dd, temperature_slider, fav_note_box, fav_status_md],
        )
        fav_dropdown.select(
            handle_load_favorite,
            inputs=[fav_dropdown],
            outputs=[sref_seed_num, prior_dd, temperature_slider, fav_note_box, fav_status_md],
        )
        fav_delete_btn.click(
            handle_delete_favorite,
            inputs=[fav_dropdown],
            outputs=[fav_dropdown, fav_status_md],
        )

        main_generate_btn.click(
            handle_generate_single,
            inputs=[
                sref_seed_num,
                prior_dd,
                temperature_slider,
                main_text_box,
                main_caption_box,
                gen_seed_num,
                num_steps_slider,
                cfg_text_slider,
                cfg_speaker_slider,
                cfg_caption_slider,
                duration_scale_slider,
                max_seconds_slider,
                t_schedule_dd,
                sway_coeff_slider,
                decoder_ckpt_box,
                priors_dir_box,
                device_dd,
            ],
            outputs=[main_audio_out, main_summary_out],
        )

        gacha_run_btn.click(
            handle_run_gacha,
            inputs=[
                gacha_text_box,
                gacha_caption_box,
                gacha_prior_dd,
                gacha_temp_slider,
                gacha_count_slider,
                gacha_mode_radio,
                gacha_start_seed_num,
                gacha_num_steps_slider,
                gacha_gen_seed_num,
                gacha_cfg_text_slider,
                gacha_cfg_speaker_slider,
                gacha_cfg_caption_slider,
                decoder_ckpt_box,
                priors_dir_box,
                device_dd,
            ],
            outputs=[
                *gacha_slot_cols,
                *gacha_slot_audios,
                *gacha_slot_states,
                gacha_selected_seed_dd,
                gacha_status_out,
            ],
        )

        for slot_btn, slot_state in zip(gacha_slot_btns, gacha_slot_states, strict=True):
            slot_btn.click(
                handle_adopt_seed,
                inputs=[slot_state, gacha_prior_dd, gacha_temp_slider],
                outputs=[sref_seed_num, prior_dd, temperature_slider, gacha_status_out],
            )

        gacha_adopt_selected_btn.click(
            handle_adopt_seed,
            inputs=[gacha_selected_seed_dd, gacha_prior_dd, gacha_temp_slider],
            outputs=[sref_seed_num, prior_dd, temperature_slider, gacha_status_out],
        )
        gacha_fav_save_btn.click(
            handle_save_gacha_favorite,
            inputs=[gacha_selected_seed_dd, gacha_prior_dd, gacha_temp_slider, gacha_fav_note_box],
            outputs=[fav_dropdown, gacha_status_out],
        )

        blend_rand_a_btn.click(handle_random_seed, outputs=[blend_seed_a])
        blend_rand_b_btn.click(handle_random_seed, outputs=[blend_seed_b])
        blend_rand_c_btn.click(handle_random_seed, outputs=[blend_seed_c])

        blend_single_btn.click(
            handle_blend_single,
            inputs=[
                blend_seed_a,
                blend_seed_b,
                blend_alpha_slider,
                blend_seed_c,
                blend_weight_c_slider,
                blend_prior_dd,
                blend_temp_slider,
                blend_num_steps_slider,
                blend_gen_seed_num,
                blend_text_box,
                blend_caption_box,
                decoder_ckpt_box,
                priors_dir_box,
                device_dd,
            ],
            outputs=[blend_audio_a, blend_audio_mix, blend_audio_b, blend_summary_out],
        )
        blend_compare_btn.click(
            handle_blend_compare,
            inputs=[
                blend_seed_a,
                blend_seed_b,
                blend_alpha_slider,
                blend_seed_c,
                blend_weight_c_slider,
                blend_prior_dd,
                blend_temp_slider,
                blend_num_steps_slider,
                blend_gen_seed_num,
                blend_text_box,
                blend_caption_box,
                decoder_ckpt_box,
                priors_dir_box,
                device_dd,
            ],
            outputs=[blend_audio_a, blend_audio_mix, blend_audio_b, blend_summary_out],
        )

    return demo


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gradio 6.6.0 WebUI for Irodori-TTS-v4.1-Small sref synthesis."
    )
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7862)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Preload base Irodori-TTS, decoder bottleneck, and default gmm prior at startup.",
    )
    parser.add_argument("--decoder-ckpt", default=None)
    parser.add_argument("--priors-dir", default=None)
    parser.add_argument("--device", default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    OUTPUTS_WEBUI_DIR.mkdir(parents=True, exist_ok=True)
    if args.preload:
        print("[gradio-sref] Preloading base TTS + bottleneck + gmm prior...", flush=True)
        msg = RUNTIME_MANAGER.preload(
            decoder_ckpt=args.decoder_ckpt,
            priors_dir=args.priors_dir,
            device=args.device,
            prior_name="gmm",
        )
        print(msg, flush=True)

    demo = build_ui(
        default_decoder_ckpt=args.decoder_ckpt,
        default_priors_dir=args.priors_dir,
        default_device=args.device,
    )
    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=bool(args.share),
        debug=bool(args.debug),
        css=CUSTOM_CSS,
        allowed_paths=[str(OUTPUTS_WEBUI_DIR.resolve())],
    )


if __name__ == "__main__":
    main()
