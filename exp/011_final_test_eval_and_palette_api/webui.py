"""Interactive Gradio WebUI for Irodori-TTS-Palette.

Control the 4 orthogonal bipolar voice axes (Pitch / Brightness / Breathiness / Expressiveness)
and any individual sparse feature (#0..#767) on top of frozen `exp/008` canonical dictionary
and `exp/010` calibrated Zero-Shot Encoder + Probe-TVD v2.

Run:
    source .venv/bin/activate
    python -m exp.011_final_test_eval_and_palette_api.webui --host 127.0.0.1 --port 7860
"""

from __future__ import annotations

import argparse
import html
import logging
import math
import random
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file

from exp.lib.io import read_json
from exp.lib.palette_api import (
    BIPOLAR_AXES,
    DEFAULT_CONCEPT_STATS,
    DEFAULT_DICTIONARY_CKPT,
    DEFAULT_ENCODER_CKPT,
    DEFAULT_ENCODER_CONFIG,
    REPO_ROOT,
    PaletteEngine,
    VoiceCode,
    apply_sparse_edits,
    steer_voice_code,
)
from exp.lib.synthesis import acoustic_summary

ROOT = Path(__file__).resolve().parent
EXP008 = ROOT.parent / "008_fullscale_disentangled_dictionary"
EXP010 = ROOT.parent / "010_calibrated_zero_shot_and_ttr"
WEBUI_OUT = ROOT / "artifacts" / "webui"

AXIS_META = (
    ("pitch", "声の高さ (Pitch)", "#0 高 ↔ #1 低", "#3b82f6"),
    ("brightness", "声の明るさ (Brightness)", "#2 暗 ↔ #3 明 (実効: +明 / -暗)", "#f59e0b"),
    ("breathiness", "息漏れ・柔らかさ (Breathiness)", "#4 息多 ↔ #5 芯有", "#10b981"),
    ("expressiveness", "抑揚・表現力 (Expressiveness)", "#6 抑揚大 ↔ #7 平坦", "#a855f7"),
)

FEATURE_LABELS: dict[int, str] = {
    0: "Pitch + (高)",
    1: "Pitch - (低)",
    2: "Brightness + (明)",
    3: "Brightness - (暗)",
    4: "Breathiness + (息多)",
    5: "Breathiness - (芯有)",
    6: "Expressiveness + (抑揚大)",
    7: "Expressiveness - (平坦)",
}

EXAMPLE_TEXTS = (
    "今日はよく晴れていますね。準備ができたら、一緒に出かけましょう。",
    "海風が心地よいですね。今夜も良い航海になりそうです。",
    "えっ、本当ですか？それはすごいですね！もう少し詳しく聞かせてください。",
)

FEATURED_PRESETS: tuple[tuple[str, str, str], ...] = (
    ("genshin:genshin:Beidou", "test", "ttr_z_full"),
    ("fgo:fgo:カーマ", "test", "zs_z_full"),
    ("fgo:fgo:宇津見エリセ", "test", "ttr_z_full"),
    ("genshin:genshin:Charlotte", "test", "zs_z_full"),
    ("fgo:fgo:アルジュナ", "test", "zs3_z_full"),
    ("arknights:arknights:melnte", "test", "ttr_z_full"),
    ("genshin:genshin:Kirara", "val", "zs_z_full"),
    ("genshin:genshin:Paimon", "val", "ttr_z_full"),
    ("genshin:genshin:Emilie", "val", "ttr_z_full"),
    ("arknights:arknights:stward", "val", "zs_z_full"),
)

CSS = """
.gradio-container {max-width: 1420px !important; margin: auto;}
#palette-hero {padding: 6px 0 4px;}
#palette-hero h1 {margin: 0; font-size: 26px; letter-spacing: -0.02em;}
#palette-hero p {margin: 4px 0 0; opacity: 0.8; font-size: 13px;}
.pal-card {
  padding: 12px 14px;
  border-radius: 10px;
  border: 1px solid var(--border-color-primary);
  background: var(--background-fill-secondary);
  margin-bottom: 10px;
}
.pal-card h4 {margin: 0 0 8px; font-size: 13px; font-weight: 600;}
.pal-legend {font-size: 11px; opacity: 0.72; margin: 0 0 10px;}
.pal-axis-row {
  display: grid;
  grid-template-columns: 150px 1fr 122px;
  gap: 10px;
  align-items: center;
  margin: 7px 0;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
}
.pal-signed-track {
  position: relative;
  height: 12px;
  border-radius: 6px;
  background: linear-gradient(
    to right,
    rgba(148,163,184,0.16) 0%,
    rgba(148,163,184,0.16) 49.4%,
    rgba(148,163,184,0.65) 49.4%,
    rgba(148,163,184,0.65) 50.6%,
    rgba(148,163,184,0.16) 50.6%,
    rgba(148,163,184,0.16) 100%
  );
  overflow: hidden;
}
.pal-bar-base {
  position: absolute;
  top: 1px;
  height: 4px;
  border-radius: 2px;
  background: #94a3b8;
  opacity: 0.85;
}
.pal-bar-edit {
  position: absolute;
  bottom: 1px;
  height: 5px;
  border-radius: 2px;
}
.pal-pills {display: flex; flex-wrap: wrap; gap: 5px; margin-top: 4px;}
.pal-pill {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 7px;
  border-radius: 999px;
  font-size: 11px;
  font-variant-numeric: tabular-nums;
  border: 1px solid var(--border-color-primary);
  background: var(--background-fill-primary);
}
.pal-pill.macro {border-color: #3b82f6;}
.pal-pill.edited {border-color: #f59e0b; background: rgba(245, 158, 11, 0.14);}
"""


@dataclass(frozen=True)
class PresetEntry:
    label: str
    character: str
    split: str
    f0_band: str
    f0_hz: float | None
    z_full: torch.Tensor  # (768,) cpu fp32
    ref_wav: str | None


def discover_presets() -> list[PresetEntry]:
    """Load pre-inferred unseen `test116` and `val116` speakers for instant 0 ms exploration."""
    presets: list[PresetEntry] = []
    seen_chars: set[str] = set()

    test_ckpt_p = ROOT / "checkpoints/test116_inferred_all.safetensors"
    test_coh_p = ROOT / "test116_cohorts.json"
    test_gal_p = ROOT / "artifacts/test116_gallery.json"
    val_ckpt_p = EXP010 / "checkpoints/val116_inferred_1clip.safetensors"
    val_coh_p = EXP008 / "cohorts.json"
    val_gal_p = EXP008 / "artifacts/val116_gallery.json"

    test_data = load_file(str(test_ckpt_p)) if test_ckpt_p.exists() else None
    test_entries = read_json(test_coh_p)["test"] if test_coh_p.exists() else []
    test_gal = read_json(test_gal_p) if test_gal_p.exists() else {}
    test_idx = {e["character"]: (i, e) for i, e in enumerate(test_entries)}

    val_data = load_file(str(val_ckpt_p)) if val_ckpt_p.exists() else None
    val_entries = read_json(val_coh_p)["validation"] if val_coh_p.exists() else []
    val_gal = read_json(val_gal_p) if val_gal_p.exists() else {}
    val_idx = {e["character"]: (i, e) for i, e in enumerate(val_entries)}

    def _add(char: str, split: str, tensor_key: str, *, featured: bool = False) -> None:
        if char in seen_chars:
            return
        if split == "test" and test_data is not None and char in test_idx:
            i, e = test_idx[char]
            z = test_data[tensor_key][i].float().cpu()
            gal = test_gal.get(char, [])
        elif split == "val" and val_data is not None and char in val_idx:
            i, e = val_idx[char]
            z = val_data[tensor_key][i].float().cpu()
            gal = val_gal.get(char, [])
        else:
            return
        ref_wav = gal[0] if gal and Path(gal[0]).exists() else None
        short_name = char.split(":")[-1]
        src = char.split(":")[0]
        band = e.get("f0_band", "?")
        f0 = e.get("f0_median_hz")
        f0_str = f"{f0:.0f}Hz" if isinstance(f0, (int, float)) and math.isfinite(f0) else "-"
        star = "★ " if featured else ""
        label = f"{star}{short_name} [{src} · {band} · {f0_str} · {split}]"
        presets.append(
            PresetEntry(
                label=label,
                character=char,
                split=split,
                f0_band=band,
                f0_hz=float(f0) if isinstance(f0, (int, float)) else None,
                z_full=z,
                ref_wav=ref_wav,
            )
        )
        seen_chars.add(char)

    for char, split, key in FEATURED_PRESETS:
        _add(char, split, key, featured=True)
    # Add remaining non-eroge test116 speakers for wide variety
    for e in test_entries:
        if not e["character"].startswith("eroge_v2:"):
            _add(e["character"], "test", "ttr_z_full", featured=False)
    for e in test_entries:
        if e["character"].startswith("eroge_v2:"):
            _add(e["character"], "test", "ttr_z_full", featured=False)
    return presets


def _coerce_path(obj: Any) -> str | None:
    if obj is None:
        return None
    if isinstance(obj, (str, Path)):
        s = str(obj).strip()
        return s or None
    if isinstance(obj, dict):
        for k in ("path", "name"):
            if obj.get(k):
                return str(obj[k])
    if hasattr(obj, "name") and getattr(obj, "name"):
        return str(obj.name)
    return None


def apply_combined_edits(
    base_voice: VoiceCode,
    decoder,
    axis_unit_steps: dict[str, float],
    *,
    pitch: float = 0.0,
    brightness: float = 0.0,
    breathiness: float = 0.0,
    expressiveness: float = 0.0,
    manual_overrides: dict[int, float] | None = None,
) -> VoiceCode:
    """Apply 4-axis bipolar sliders followed by optional manual sparse feature overrides."""
    edited = steer_voice_code(
        base_voice,
        decoder,
        axis_unit_steps,
        pitch=pitch,
        brightness=brightness,
        breathiness=breathiness,
        expressiveness=expressiveness,
    )
    if manual_overrides:
        edited = apply_sparse_edits(edited, decoder, manual_overrides)
    return edited


def render_feature_dashboard(
    base_voice: VoiceCode | None,
    edited_voice: VoiceCode | None,
    *,
    macro_features: int = 64,
    manual_overrides: dict[int, float] | None = None,
) -> str:
    """Render an HTML summary showing 4 bipolar axes and active Macro/Fine sparse features."""
    if base_voice is None or edited_voice is None:
        return (
            '<div class="pal-card"><h4>特徴モニター</h4>'
            '<p class="pal-legend">左パネルで話者を選択、または参照音声から音声コードを抽出すると、'
            '4軸バイポーラ値と活性スパース特徴（Macro k=8 + Fine k=24）がここに表示されます。</p></div>'
        )

    zb = base_voice.z_full.detach().cpu().float().numpy()
    ze = edited_voice.z_full.detach().cpu().float().numpy()
    overrides = manual_overrides or {}

    # 1. Bipolar signed bars
    max_abs_s = 1.5
    axis_rows = []
    for key, label, _, color in AXIS_META:
        pos_i, neg_i = BIPOLAR_AXES[key]
        s_b = float(zb[pos_i] - zb[neg_i])
        s_e = float(ze[pos_i] - ze[neg_i])
        alpha = float(edited_voice.steering.get(key, 0.0))
        scale = max(max_abs_s, abs(s_b), abs(s_e))

        def _seg(val: float) -> tuple[float, float]:
            w = min(50.0, 50.0 * abs(val) / scale)
            left = 50.0 - w if val < 0 else 50.0
            return left, w

        lb, wb = _seg(s_b)
        le, we = _seg(s_e)
        axis_rows.append(
            f'<div class="pal-axis-row">'
            f'<span>{html.escape(label)}</span>'
            f'<div class="pal-signed-track">'
            f'<div class="pal-bar-base" style="left:{lb:.2f}%;width:{wb:.2f}%"></div>'
            f'<div class="pal-bar-edit" style="left:{le:.2f}%;width:{we:.2f}%;background:{color}"></div>'
            f'</div>'
            f'<span>{s_b:+.2f} → <b>{s_e:+.2f}</b> ({alpha:+.1f})</span>'
            f'</div>'
        )

    # 2. Active sparse pills (Macro + top 16 Fine)
    macro_idx = [i for i in range(macro_features) if ze[i] > 1e-6 or i in overrides]
    macro_idx.sort(key=lambda i: (-float(ze[i]), i))
    fine_idx = [i for i in range(macro_features, len(ze)) if ze[i] > 1e-6 or i in overrides]
    fine_idx.sort(key=lambda i: (-float(ze[i]), i))

    def _pill(idx: int, is_macro: bool) -> str:
        cls = "pal-pill"
        if idx in overrides or abs(float(ze[idx] - zb[idx])) > 1e-4:
            cls += " edited"
        elif is_macro:
            cls += " macro"
        name = FEATURE_LABELS.get(idx, f"#{idx}")
        return f'<span class="{cls}">{html.escape(name)}: <b>{float(ze[idx]):.2f}</b></span>'

    macro_pills = "".join(_pill(i, True) for i in macro_idx) or '<span class="pal-legend">なし</span>'
    fine_pills = "".join(_pill(i, False) for i in fine_idx[:16]) or '<span class="pal-legend">なし</span>'
    extra_fine = max(0, len(fine_idx) - 16)
    extra_note = f' <span class="pal-legend">…他 {extra_fine} 個</span>' if extra_fine > 0 else ""

    n_macro = int((ze[:macro_features] > 1e-6).sum())
    n_fine = int((ze[macro_features:] > 1e-6).sum())
    n_changed = int((np.abs(ze - zb) > 1e-4).sum())
    src_label = html.escape(str(base_voice.metadata.get("display_name", base_voice.mode)))

    return (
        f'<div class="pal-card">'
        f'<h4>4 軸直交バイポーラ・メータ（{src_label}）</h4>'
        f'<p class="pal-legend">上段グレー: 基準値 ／ 下段カラー: 編集後（括弧内はスライダー α） · '
        f'活性特徴: Macro <b>{n_macro}</b> + Fine <b>{n_fine}</b> · 変更 <b>{n_changed}</b> 個</p>'
        f'{"".join(axis_rows)}'
        f'</div>'
        f'<div class="pal-card">'
        f'<h4>活性スパース特徴（黄枠 = 編集済み）</h4>'
        f'<div class="pal-legend">Macro (#0〜#63)</div>'
        f'<div class="pal-pills">{macro_pills}</div>'
        f'<div class="pal-legend" style="margin-top:8px;">Fine (#64〜#767, 上位16個)</div>'
        f'<div class="pal-pills">{fine_pills}{extra_note}</div>'
        f'</div>'
    )


def active_feature_table(
    base_voice: VoiceCode | None,
    edited_voice: VoiceCode | None,
    *,
    macro_features: int = 64,
) -> list[list[Any]]:
    """Build rows `[feature_id, layer, label, base_val, edited_val]` for the advanced Dataframe."""
    if base_voice is None or edited_voice is None:
        return []
    zb = base_voice.z_full.detach().cpu().float().numpy()
    ze = edited_voice.z_full.detach().cpu().float().numpy()
    active = [i for i in range(len(ze)) if zb[i] > 1e-6 or ze[i] > 1e-6]
    active.sort(key=lambda i: (0 if i < macro_features else 1, -max(float(zb[i]), float(ze[i])), i))
    rows = []
    for i in active:
        layer = "Macro" if i < macro_features else "Fine"
        label = FEATURE_LABELS.get(i, "Guided" if i < 8 else ("Macro" if i < macro_features else "Fine"))
        rows.append([int(i), layer, label, round(float(zb[i]), 4), round(float(ze[i]), 4)])
    return rows


def format_acoustic_comparison(
    edited_ac: dict[str, Any],
    *,
    gen_ms: float,
    base_ac: dict[str, Any] | None = None,
    locked_frames: int | None = None,
    use_coarse: bool = False,
) -> str:
    """Format human-readable acoustic readouts & delta vs base audio."""
    f0_e = edited_ac.get("f0_median_hz")
    c_e = edited_ac.get("spectral_centroid_hz")
    iqr_e = edited_ac.get("f0_iqr_hz")
    dur_e = edited_ac.get("duration_s", 0.0)
    mode_tag = "Macro のみ (k=8)" if use_coarse else "フル (Macro k=8 + Fine k=24)"
    lock_tag = f"発話長ロック ({locked_frames} frames)" if locked_frames is not None else "自由発話長"

    parts = [
        f"**生成完了** ({gen_ms / 1000.0:.2f} s · {dur_e:.2f} 秒 · {mode_tag} · {lock_tag})",
        f"- 編集後: **F0 中央値** `{f0_e:.1f} Hz`" if f0_e is not None else "- 編集後: **F0 中央値** `N/A`",
    ]
    if c_e is not None:
        parts[-1] += f" / **スペクトル重心** `{c_e:.0f} Hz`"
    if iqr_e is not None:
        parts[-1] += f" / **F0 IQR** `{iqr_e:.1f} Hz`"

    if base_ac is not None:
        f0_b = base_ac.get("f0_median_hz")
        c_b = base_ac.get("spectral_centroid_hz")
        diffs = []
        if f0_e is not None and f0_b is not None and f0_b > 0 and f0_e > 0:
            dst = 12.0 * math.log2(f0_e / f0_b)
            diffs.append(f"ΔF0 `{dst:+.2f} st` (`{f0_b:.1f} → {f0_e:.1f} Hz`)")
        if c_e is not None and c_b is not None:
            diffs.append(f"Δ重心 `{c_e - c_b:+.0f} Hz` (`{c_b:.0f} → {c_e:.0f} Hz`)")
        if diffs:
            parts.append("- 基準音声比: " + " / ".join(diffs))
    return "\n".join(parts)


class PaletteWebSession:
    """Thread-safe controller wrapping `PaletteEngine` + preset catalog for Gradio callbacks."""

    def __init__(self, engine: PaletteEngine, presets: list[PresetEntry], out_dir: Path = WEBUI_OUT):
        self.engine = engine
        self.presets = presets
        self.preset_by_label = {p.label: p for p in presets}
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def load_preset(self, label: str) -> tuple[VoiceCode, str | None, str]:
        if label not in self.preset_by_label:
            raise ValueError(f"プリセット話者が見つかりません: {label}")
        p = self.preset_by_label[label]
        with self._lock, torch.no_grad():
            z = p.z_full.to(self.engine.device)
            tok_f = self.engine.decoder.decode_sparse(z[None])[0]
            z_c = z.clone()
            z_c[self.engine.decoder.macro_features :] = 0.0
            tok_c = self.engine.decoder.decode_sparse(z_c[None])[0]
        vc = VoiceCode(
            z_full=z.detach(),
            tokens_coarse=tok_c.detach(),
            tokens_full=tok_f.detach(),
            mode="preset",
            elapsed_ms=0.0,
            num_clips=1,
            metadata={"display_name": p.label, "character": p.character, "split": p.split},
        )
        status = f"プリセット話者を読み込みました: **{p.label}**"
        return vc, p.ref_wav, status

    def encode_uploaded(
        self,
        primary_audio: Any,
        extra_audios: list[Any] | None,
        mode_choice: str,
    ) -> tuple[VoiceCode, str]:
        paths: list[Path] = []
        p0 = _coerce_path(primary_audio)
        if p0 is not None:
            paths.append(Path(p0))
        if extra_audios:
            for item in extra_audios:
                px = _coerce_path(item)
                if px is not None and Path(px) not in paths:
                    paths.append(Path(px))
        if not paths:
            raise ValueError("参照音声（WAV/FLAC 等）を 1 ファイル以上指定してください。")

        mode = "refined" if "refined" in mode_choice.lower() else "fast"
        with self._lock:
            vc = self.engine.encode_wavs(paths, mode=mode)
        vc.metadata["display_name"] = f"参照音声 ({len(paths)} clip · {mode})"
        status = (
            f"参照音声 {len(paths)} 件から抽出完了 "
            f"(**{mode}** · `{vc.elapsed_ms:.1f} ms`)"
        )
        return vc, status

    def load_code_file(self, code_file: Any) -> tuple[VoiceCode, str]:
        p = _coerce_path(code_file)
        if p is None:
            raise ValueError("`.safetensors` 音声コードファイルを選択してください。")
        vc = VoiceCode.load(p, device=self.engine.device)
        if "display_name" not in vc.metadata:
            vc.metadata["display_name"] = Path(p).name
        status = f"音声コードを読み込みました: **{Path(p).name}** (mode=`{vc.mode}`)"
        return vc, status

    def export_code(self, voice: VoiceCode | None, suffix: str = "edited") -> str:
        if voice is None:
            raise ValueError("先に話者を選択するか、参照音声から抽出してください。")
        out = self.out_dir / f"voice_{suffix}_{uuid.uuid4().hex[:8]}.safetensors"
        voice.save(out)
        return str(out)

    def synthesize_voice(
        self,
        voice: VoiceCode,
        *,
        text: str,
        seed: int,
        steps: int,
        cfg_scale: float,
        use_coarse: bool,
        fixed_frames: int | None,
        tag: str,
    ) -> tuple[str, dict[str, Any], int, float]:
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("生成するテキストを入力してください。")
        out_wav = self.out_dir / f"{tag}_{uuid.uuid4().hex[:8]}.wav"
        t0 = time.perf_counter()
        with self._lock:
            wav, sr, frames = self.engine.synthesize(
                clean_text,
                voice,
                seed=int(seed),
                steps=int(steps),
                cfg_scale=float(cfg_scale),
                use_coarse=bool(use_coarse),
                fixed_frames=fixed_frames,
                output_path=out_wav,
            )
        gen_ms = (time.perf_counter() - t0) * 1000.0
        ac = acoustic_summary(wav, sr)
        return str(out_wav), ac, frames, gen_ms


def build_demo(session: PaletteWebSession):
    """Build the Gradio 6 interactive Blocks application."""
    import gradio as gr

    preset_labels = [p.label for p in session.presets]
    initial_voice: VoiceCode | None = None
    initial_ref_wav: str | None = None
    initial_status = "左パネルで話者を選択、または参照音声から抽出してください。"
    if preset_labels:
        initial_voice, initial_ref_wav, initial_status = session.load_preset(preset_labels[0])

    macro_n = session.engine.decoder.macro_features

    def _compute_edited(
        base_vc: VoiceCode | None,
        pitch: float,
        bright: float,
        breath: float,
        expr: float,
        overrides: dict[int, float] | None,
    ) -> VoiceCode | None:
        if base_vc is None:
            return None
        return apply_combined_edits(
            base_vc,
            session.engine.decoder,
            session.engine.axis_unit_steps,
            pitch=pitch,
            brightness=bright,
            breathiness=breath,
            expressiveness=expr,
            manual_overrides=overrides,
        )

    def _refresh_view(
        base_vc: VoiceCode | None,
        pitch: float,
        bright: float,
        breath: float,
        expr: float,
        overrides: dict[int, float] | None,
    ):
        edited = _compute_edited(base_vc, pitch, bright, breath, expr, overrides)
        html_view = render_feature_dashboard(
            base_vc, edited, macro_features=macro_n, manual_overrides=overrides
        )
        tbl = active_feature_table(base_vc, edited, macro_features=macro_n)
        return html_view, tbl

    def _on_load_preset(label: str):
        try:
            vc, ref_wav, status = session.load_preset(label)
            html_view, tbl = _refresh_view(vc, 0.0, 0.0, 0.0, 0.0, {})
            return vc, {}, None, ref_wav, status, 0.0, 0.0, 0.0, 0.0, html_view, tbl
        except Exception as exc:
            logging.exception("Preset load failed")
            raise gr.Error(str(exc)) from exc

    def _on_encode_audio(primary_audio, extra_files, mode_choice):
        try:
            vc, status = session.encode_uploaded(primary_audio, extra_files, mode_choice)
            html_view, tbl = _refresh_view(vc, 0.0, 0.0, 0.0, 0.0, {})
            return vc, {}, None, status, 0.0, 0.0, 0.0, 0.0, html_view, tbl
        except Exception as exc:
            logging.exception("Reference encode failed")
            raise gr.Error(str(exc)) from exc

    def _on_load_code(code_file):
        try:
            vc, status = session.load_code_file(code_file)
            html_view, tbl = _refresh_view(vc, 0.0, 0.0, 0.0, 0.0, {})
            return vc, {}, None, status, 0.0, 0.0, 0.0, 0.0, html_view, tbl
        except Exception as exc:
            logging.exception("VoiceCode load failed")
            raise gr.Error(str(exc)) from exc

    def _on_reset_sliders(base_vc, overrides):
        html_view, tbl = _refresh_view(base_vc, 0.0, 0.0, 0.0, 0.0, overrides)
        return 0.0, 0.0, 0.0, 0.0, html_view, tbl

    def _on_add_override(base_vc, overrides, feat_id, feat_val, pitch, bright, breath, expr):
        try:
            if base_vc is None:
                raise ValueError("先に話者を読み込んでください。")
            idx = int(feat_id)
            if idx < 0 or idx >= int(base_vc.z_full.numel()):
                raise ValueError(f"特徴 ID は 0〜{int(base_vc.z_full.numel()) - 1} の範囲で指定してください。")
            new_ov = dict(overrides or {})
            new_ov[idx] = max(float(feat_val), 0.0)
            html_view, tbl = _refresh_view(base_vc, pitch, bright, breath, expr, new_ov)
            return new_ov, html_view, tbl, f"特徴 `#{idx}` を `{new_ov[idx]:.3f}` に設定しました。"
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def _on_clear_overrides(base_vc, pitch, bright, breath, expr):
        html_view, tbl = _refresh_view(base_vc, pitch, bright, breath, expr, {})
        return {}, html_view, tbl, "個別特徴の上書きをリセットしました。"

    def _on_export_code(base_vc, pitch, bright, breath, expr, overrides):
        try:
            edited = _compute_edited(base_vc, pitch, bright, breath, expr, overrides)
            return session.export_code(edited, suffix="steered")
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def _on_generate(
        base_vc: VoiceCode | None,
        overrides: dict[int, float] | None,
        base_cache: dict[str, Any] | None,
        text: str,
        pitch: float,
        bright: float,
        breath: float,
        expr: float,
        seed: int,
        randomize_seed: bool,
        steps: int,
        cfg_scale: float,
        use_coarse: bool,
        lock_duration: bool,
        also_generate_base: bool,
    ):
        try:
            if base_vc is None:
                raise ValueError("先に話者を選択するか、参照音声から音声コードを抽出してください。")
            eff_seed = random.randint(0, 2**31 - 1) if randomize_seed else int(seed)
            edited = _compute_edited(base_vc, pitch, bright, breath, expr, overrides)
            assert edited is not None

            cache = dict(base_cache) if base_cache else None
            # Reuse cached base frames only if text + seed + coarse flag match
            cache_matches = (
                cache is not None
                and cache.get("text") == text.strip()
                and cache.get("seed") == eff_seed
                and cache.get("use_coarse") == bool(use_coarse)
            )
            base_wav_out = cache["wav"] if cache_matches else gr.update()
            base_ac = cache["ac"] if cache_matches else None
            fixed_frames = cache["frames"] if (lock_duration and cache_matches) else None

            if also_generate_base or (lock_duration and not cache_matches):
                b_wav, b_ac, b_frames, _ = session.synthesize_voice(
                    base_vc,
                    text=text,
                    seed=eff_seed,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    use_coarse=use_coarse,
                    fixed_frames=None,
                    tag="base",
                )
                cache = {
                    "text": text.strip(),
                    "seed": eff_seed,
                    "use_coarse": bool(use_coarse),
                    "wav": b_wav,
                    "ac": b_ac,
                    "frames": b_frames,
                }
                base_wav_out = b_wav
                base_ac = b_ac
                if lock_duration:
                    fixed_frames = b_frames

            e_wav, e_ac, _, gen_ms = session.synthesize_voice(
                edited,
                text=text,
                seed=eff_seed,
                steps=steps,
                cfg_scale=cfg_scale,
                use_coarse=use_coarse,
                fixed_frames=fixed_frames,
                tag="steered",
            )
            summary_md = format_acoustic_comparison(
                e_ac,
                gen_ms=gen_ms,
                base_ac=base_ac,
                locked_frames=fixed_frames,
                use_coarse=use_coarse,
            )
            return e_wav, base_wav_out, cache, eff_seed, summary_md
        except Exception as exc:
            logging.exception("Synthesis failed")
            raise gr.Error(str(exc)) from exc

    init_html, init_tbl = _refresh_view(initial_voice, 0.0, 0.0, 0.0, 0.0, {})

    with gr.Blocks(title="Irodori-TTS-Palette WebUI") as demo:
        base_voice_state = gr.State(initial_voice)
        overrides_state = gr.State({})
        base_audio_cache = gr.State(None)

        gr.HTML(
            '<div id="palette-hero">'
            "<h1>Irodori-TTS-Palette — 特徴制御 TTS WebUI</h1>"
            "<p>凍結 exp/008 正準 Disentangled Matryoshka 辞書 ＋ exp/010 Zero-Shot Encoder / Probe-TVD v2。"
            "任意の参照音声（文字起こし不要）やプリセット話者から、4 軸直交スライダーと 768 個のスパース特徴を操作して音声を生成できます。</p>"
            "</div>"
        )

        with gr.Row():
            # === Left Column: Voice Source & Feature Monitor ===
            with gr.Column(scale=5):
                with gr.Tabs():
                    with gr.Tab("プリセット話者"):
                        preset_dd = gr.Dropdown(
                            choices=preset_labels,
                            value=preset_labels[0] if preset_labels else None,
                            label="未知テスト/検証話者（0 ms 即時読込 · ★ = おすすめ多様な帯域）",
                        )
                        load_preset_btn = gr.Button("この話者を読み込む", variant="primary")
                        preset_ref_audio = gr.Audio(
                            value=initial_ref_wav,
                            label="プリセット話者のオリジナル参照音声（試聴用）",
                            interactive=False,
                        )

                    with gr.Tab("参照音声からクローン"):
                        ref_audio_in = gr.Audio(
                            sources=["upload", "microphone"],
                            type="filepath",
                            label="メイン参照音声（WAV / FLAC / マイク録音、0.2〜6秒推奨・文字起こし不要）",
                        )
                        extra_refs_in = gr.File(
                            file_count="multiple",
                            file_types=["audio"],
                            label="追加の参照クリップ（任意・計2〜3クリップでマルチクリップ平均）",
                        )
                        encode_mode_radio = gr.Radio(
                            choices=[
                                "Fast Mode (~3 ms · 話者固有の鋭さ重視)",
                                "Refined Mode (~580 ms · Probe-TVD v2 · 再現度＆ステアリング幅重視)",
                            ],
                            value="Refined Mode (~580 ms · Probe-TVD v2 · 再現度＆ステアリング幅重視)",
                            label="エンコードモード",
                        )
                        encode_btn = gr.Button("参照音声から音声コードを抽出", variant="primary")

                    with gr.Tab("VoiceCode 読込 / 保存"):
                        code_file_in = gr.File(
                            file_types=[".safetensors"],
                            label="保存済み VoiceCode (.safetensors)",
                        )
                        load_code_btn = gr.Button("VoiceCode を読み込む", variant="secondary")
                        export_code_btn = gr.Button("現在の編集済み VoiceCode をエクスポート")
                        exported_code_out = gr.File(label="ダウンロード (.safetensors)")

                voice_status_md = gr.Markdown(initial_status)
                feature_html = gr.HTML(init_html)

            # === Right Column: 4-Axis Controls, Advanced Sparse Editor & Synthesis ===
            with gr.Column(scale=7):
                gr.Markdown("### 1. 4 軸直交バイポーラ特徴コントロール（α スライダー）")
                with gr.Row():
                    pitch_sl = gr.Slider(
                        -2.5, 2.5, value=0.0, step=0.1, label="声の高さ (Pitch: 低 ↔ 高)"
                    )
                    bright_sl = gr.Slider(
                        -2.5, 2.5, value=0.0, step=0.1, label="声の明るさ (Brightness: 暗 ↔ 明)"
                    )
                with gr.Row():
                    breath_sl = gr.Slider(
                        -2.5, 2.5, value=0.0, step=0.1, label="息漏れ・柔らかさ (Breathiness: 芯有 ↔ 息多)"
                    )
                    expr_sl = gr.Slider(
                        -2.5, 2.5, value=0.0, step=0.1, label="抑揚・表現力 (Expressiveness: 平坦 ↔ 抑揚大)"
                    )
                reset_sliders_btn = gr.Button("4 軸スライダーを 0 にリセット", size="sm")

                with gr.Accordion("上級者向け：個別スパース特徴エディタ (#0〜#767)", open=False):
                    gr.Markdown(
                        "Macro (`#0〜#63`, うち `#0〜#7` は 4 軸バイポーラ) および Fine (`#64〜#767`) の任意の次元を直接上書きできます。"
                    )
                    with gr.Row():
                        feat_id_num = gr.Number(value=64, precision=0, minimum=0, maximum=767, label="特徴 ID (0〜767)")
                        feat_val_num = gr.Slider(0.0, 3.0, value=0.5, step=0.05, label="活性強度 (z)")
                        apply_feat_btn = gr.Button("この特徴を適用", size="sm")
                        clear_feat_btn = gr.Button("個別上書きをクリア", size="sm")
                    override_status_md = gr.Markdown("")
                    active_table = gr.Dataframe(
                        value=init_tbl,
                        headers=["Feature ID", "Layer", "Label", "Base z", "Edited z"],
                        datatype=["number", "str", "str", "number", "number"],
                        interactive=False,
                        label="現在活性なスパース特徴一覧",
                    )

                gr.Markdown("### 2. テキスト＆音声生成")
                text_in = gr.Textbox(
                    value=EXAMPLE_TEXTS[0],
                    lines=2,
                    label="読み上げテキスト（日本語）",
                )
                with gr.Row():
                    for idx, ex in enumerate(EXAMPLE_TEXTS):
                        btn = gr.Button(f"例文 {idx + 1}", size="sm")
                        btn.click(fn=lambda t=ex: t, inputs=None, outputs=text_in)

                with gr.Row():
                    seed_num = gr.Number(value=42, precision=0, label="Seed")
                    rand_seed_cb = gr.Checkbox(value=False, label="ランダム Seed")
                    steps_sl = gr.Slider(16, 48, value=32, step=4, label="Steps")
                    cfg_sl = gr.Slider(1.0, 5.0, value=3.0, step=0.25, label="CFG Scale")

                with gr.Row():
                    lock_dur_cb = gr.Checkbox(
                        value=True,
                        label="基準音声と発話長をロック（純粋な声質変化だけ A/B 比較）",
                    )
                    coarse_cb = gr.Checkbox(
                        value=False,
                        label="Macro のみ (k=8) で生成",
                    )

                with gr.Row():
                    gen_btn = gr.Button("編集後の特徴で生成", variant="primary", scale=2)
                    gen_ab_btn = gr.Button("基準音声 (編集なし) も含めて A/B 生成", variant="secondary", scale=1)

                with gr.Row():
                    steered_audio_out = gr.Audio(label="生成音声（編集後 / Steered）", type="filepath")
                    base_audio_out = gr.Audio(label="基準音声（編集なし / Base）", type="filepath")

                acoustic_md = gr.Markdown("上のボタンを押して音声を生成してください。")

        # === Event wiring ===
        sliders = [pitch_sl, bright_sl, breath_sl, expr_sl]

        load_preset_btn.click(
            fn=_on_load_preset,
            inputs=[preset_dd],
            outputs=[
                base_voice_state,
                overrides_state,
                base_audio_cache,
                preset_ref_audio,
                voice_status_md,
                pitch_sl,
                bright_sl,
                breath_sl,
                expr_sl,
                feature_html,
                active_table,
            ],
        )

        encode_btn.click(
            fn=_on_encode_audio,
            inputs=[ref_audio_in, extra_refs_in, encode_mode_radio],
            outputs=[
                base_voice_state,
                overrides_state,
                base_audio_cache,
                voice_status_md,
                pitch_sl,
                bright_sl,
                breath_sl,
                expr_sl,
                feature_html,
                active_table,
            ],
        )

        load_code_btn.click(
            fn=_on_load_code,
            inputs=[code_file_in],
            outputs=[
                base_voice_state,
                overrides_state,
                base_audio_cache,
                voice_status_md,
                pitch_sl,
                bright_sl,
                breath_sl,
                expr_sl,
                feature_html,
                active_table,
            ],
        )

        for sl in sliders:
            sl.change(
                fn=_refresh_view,
                inputs=[base_voice_state, *sliders, overrides_state],
                outputs=[feature_html, active_table],
            )

        reset_sliders_btn.click(
            fn=_on_reset_sliders,
            inputs=[base_voice_state, overrides_state],
            outputs=[*sliders, feature_html, active_table],
        )

        apply_feat_btn.click(
            fn=_on_add_override,
            inputs=[base_voice_state, overrides_state, feat_id_num, feat_val_num, *sliders],
            outputs=[overrides_state, feature_html, active_table, override_status_md],
        )

        clear_feat_btn.click(
            fn=_on_clear_overrides,
            inputs=[base_voice_state, *sliders],
            outputs=[overrides_state, feature_html, active_table, override_status_md],
        )

        export_code_btn.click(
            fn=_on_export_code,
            inputs=[base_voice_state, *sliders, overrides_state],
            outputs=[exported_code_out],
        )

        gen_btn.click(
            fn=lambda *a: _on_generate(*a, also_generate_base=False),
            inputs=[
                base_voice_state,
                overrides_state,
                base_audio_cache,
                text_in,
                *sliders,
                seed_num,
                rand_seed_cb,
                steps_sl,
                cfg_sl,
                coarse_cb,
                lock_dur_cb,
            ],
            outputs=[steered_audio_out, base_audio_out, base_audio_cache, seed_num, acoustic_md],
        )

        gen_ab_btn.click(
            fn=lambda *a: _on_generate(*a, also_generate_base=True),
            inputs=[
                base_voice_state,
                overrides_state,
                base_audio_cache,
                text_in,
                *sliders,
                seed_num,
                rand_seed_cb,
                steps_sl,
                cfg_sl,
                coarse_cb,
                lock_dur_cb,
            ],
            outputs=[steered_audio_out, base_audio_out, base_audio_cache, seed_num, acoustic_md],
        )

    return demo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Irodori-TTS-Palette Interactive WebUI")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--precision", type=str, default=None, choices=("bf16", "fp32"))
    parser.add_argument("--dictionary-ckpt", type=Path, default=DEFAULT_DICTIONARY_CKPT)
    parser.add_argument("--encoder-ckpt", type=Path, default=DEFAULT_ENCODER_CKPT)
    parser.add_argument("--encoder-config", type=Path, default=DEFAULT_ENCODER_CONFIG)
    parser.add_argument("--concept-stats", type=Path, default=DEFAULT_CONCEPT_STATS)
    args = parser.parse_args(argv)

    precision = args.precision or ("fp32" if args.device == "cpu" else "bf16")
    print(f"[Palette WebUI] Loading engine on {args.device} ({precision})...", flush=True)
    engine = PaletteEngine.from_checkpoints(
        dictionary_ckpt=args.dictionary_ckpt,
        encoder_ckpt=args.encoder_ckpt,
        encoder_config=args.encoder_config,
        concept_stats=args.concept_stats,
        device=args.device,
        precision=precision,
        load_codec=True,
    )
    presets = discover_presets()
    print(f"[Palette WebUI] Loaded {len(presets)} preset speakers. Launching on http://{args.host}:{args.port}", flush=True)
    session = PaletteWebSession(engine, presets)
    demo = build_demo(session)
    demo.queue(default_concurrency_limit=1).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        css=CSS,
        allowed_paths=[str(REPO_ROOT), str(WEBUI_OUT)],
    )


if __name__ == "__main__":
    main()
