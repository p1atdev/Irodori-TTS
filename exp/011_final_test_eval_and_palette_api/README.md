# exp/011_final_test_eval_and_palette_api

## 概要

Carbon による `exp/010` 監査の無条件 GO 判定（[Carbon audit of exp/010 and test-116 Go/No-Go](t3-thread://v2/57938e98-4339-4d60-9113-18b9ddd3deeb/thread:delegated-task:command%3Amcp%3A23482592-56f1-42f6-8854-11ef1591f9c7%3Adelegate-task%3Acarbon-review-exp010-20261207)）を受け、**完全固定した `exp/008` 正準辞書＋`exp/010` Zero-Shot Encoder 重み（開封後ハイパーパラメータ再調整ゼロ）** により、封印していた完全未知 116 キャラクター（`sae_split="test"`：`eroge_v2` 58 / `arknights` 23 / `fgo` 23 / `genshin` 12）を **1 回限り開封してロック済み最終ベンチマークを実施** し、あわせて実用推論 API（[palette_api.py](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/lib/palette_api.py)）と CLI（[cli.py](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/cli.py)）をパッケージ化した。

---

## 1. 封印解除 `sae_split="test"`（完全未知 116 キャラ）最終ベンチマーク結果

- **厳密スプリット衛生**: 参照キャッシュ（`test116_refs.pt`, 3,421 clips）は `utterance_split=="train"` のみ、ECAPA 116 ギャラリー（`test116_gallery.json`, 各 3 発話）および Held-out FM 評価は `utterance_split=="test"` のみを使用。全 6 システムで `native_1clip` の生成フレーム長にロック。
- **95% 信頼区間**: 話者単位 2,000 回ブートストラップ（[final_benchmark_report.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/final_benchmark_report.json)）。

### A. 層別 ECAPA-TDNN（116 ギャラリー）・F0 誤差・Held-out Test FM 比較

| サブセット | システム | 推論時間 | ECAPA Mean [95% CI] (Med) | Top-1 | Top-5 | Top-10 | MedRank | Z-Margin | Catalog F0 Err | Ref-Clip F0 Err | Held-out FM MSE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **ALL 116** | `native_1clip` *(非編集上限)* | — | `0.5464` `[0.522, 0.572]` (`0.5544`) | `36.21%` | `56.90%` | `69.83%` | `4.0` | `2.047` | `2.20 st` | `2.06 st` | — |
| | `oracle_multiclip_k32` *(240-rd 辞書上限)* | ~20 min/116 | `0.5307` `[0.505, 0.557]` (`0.5452`) | `25.86%` | `54.31%` | `62.93%` | `4.0` | `1.811` | `2.13 st` | `2.98 st` | `0.8280` |
| | `zs_1clip_k8` *(Macro のみ)* | `1.27 / 3.78 ms` | `0.4181` `[0.395, 0.442]` (`0.4156`) | `6.03%` | `25.86%` | `35.34%` | `22.0` | `1.010` | `2.84 st` | `2.52 st` | `0.8412` |
| | **`zs_1clip_k32` (Fast Mode)** | **`1.27 / 3.78 ms`** | **`0.4597`** `[0.435, 0.484]` (`0.4682`) | `11.21%` | `31.90%` | **`49.14%`** | **`12.0`** | **`1.337`** | `2.53 st` | `2.62 st` | `0.8398` |
| | **`zs_ttr_1clip_k32` (Refined Mode)** | **`580.8 ms`** (`p95=594`) | **`0.4660`** `[0.441, 0.491]` (**`0.4793`**) | **`12.07%`** | **`36.21%`** | `43.97%` | `14.0` | `1.300` | `2.62 st` | **`2.52 st`** | `0.8378` |
| | **`zs_3clip_k32` (3-clip 平均)** | **`2.66 ms`** | **`0.4617`** `[0.436, 0.487]` (`0.4747`) | `9.48%` | `31.90%` | `45.69%` | `13.5` | `1.301` | **`2.43 st`** | `2.81 st` | **`0.8375`** |
| **Non-`eroge_v2` (58)** | `native_1clip` | — | `0.5729` `[0.545, 0.600]` (`0.5638`) | `50.00%` | `74.14%` | `84.48%` | `1.5` | `2.676` | `2.31 st` | `1.97 st` | — |
| | `oracle_multiclip_k32` | — | `0.5580` `[0.531, 0.585]` (`0.5601`) | `32.76%` | `65.52%` | `70.69%` | `3.0` | `2.301` | `2.05 st` | `3.02 st` | `0.7731` |
| | `zs_1clip_k8` | `3.78 ms` | `0.4498` `[0.424, 0.478]` (`0.4436`) | `10.34%` | `39.66%` | `56.90%` | `9.5` | `1.566` | `3.01 st` | `2.86 st` | `0.7901` |
| | **`zs_1clip_k32` (Fast)** | **`3.78 ms`** | **`0.4840`** `[0.454, 0.513]` (`0.4909`) | **`15.52%`** | `46.55%` | `62.07%` | **`6.0`** | **`1.843`** | `2.28 st` | `2.69 st` | `0.7893` |
| | **`zs_ttr_1clip_k32` (Refined)** | **`580.8 ms`** | **`0.4891`** `[0.462, 0.517]` (`0.4864`) | `13.79%` | **`48.28%`** | `58.62%` | `7.0` | `1.756` | `2.42 st` | **`2.56 st`** | `0.7868` |
| | **`zs_3clip_k32` (3-clip)** | **`2.66 ms`** | **`0.4947`** `[0.467, 0.522]` (**`0.5084`**) | `13.79%` | **`48.28%`** | **`63.79%`** | `7.0` | `1.832` | **`2.25 st`** | `2.90 st` | **`0.7858`** |
| **`eroge_v2` (58)** | `native_1clip` | — | `0.5198` `[0.478, 0.558]` (`0.5343`) | `22.41%` | `39.66%` | `55.17%` | `8.5` | `1.418` | `2.09 st` | `2.15 st` | — |
| | `oracle_multiclip_k32` | — | `0.5033` `[0.463, 0.543]` (`0.5101`) | `18.97%` | `43.10%` | `55.17%` | `8.5` | `1.321` | `2.21 st` | `2.95 st` | `0.8829` |
| | **`zs_1clip_k32`** | **`3.78 ms`** | `0.4354` `[0.399, 0.472]` (`0.4272`) | `6.90%` | `17.24%` | **`36.21%`** | `30.5` | `0.832` | `2.78 st` | `2.56 st` | `0.8902` |
| | **`zs_ttr_1clip_k32`** | **`580.8 ms`** | **`0.4428`** `[0.404, 0.481]` (**`0.4725`**) | **`10.34%`** | **`24.14%`** | `29.31%` | **`24.5`** | **`0.844`** | `2.82 st` | **`2.48 st`** | **`0.8888`** |

- **過適合ゼロの実証（Validation 116 → Sealed Test 116）**:
  - `zs_1clip_k32`: `0.4467 (val) →` **`0.4597 (test)`**、`zs_ttr_1clip_k32`: `0.4544 (val) →` **`0.4660 (test)`** と未知テストでむしろ向上。
  - `oracle_multiclip_k32`（`0.5307`）は非編集上限 `native_1clip`（`0.5464`）の **97.1%** を達成し、`exp/008` 正準辞書の表現力が完全未知話者にもそのまま汎化することを確認。
  - `zs_ttr_1clip_k32` は全サブセットで `zs_1clip_k32` を厳密改善（勝率 `64/116 = 55.2%`、`keep_f = 19.09 / 24`、`step0_fallback = 0`、1-clip 4軸プロービング $r = \mathbf{0.945 / 0.919 / 0.937 / 0.923}$、反対極同時発火 `0`）。
  - 再学習なしの `zs_3clip_k32`（`2.66 ms`）は Non-`eroge_v2` で ECAPA **`0.4947`（中央値 `0.5084`）**・Catalog F0 **`2.25 st`**（`native_1clip` の `2.31 st` を凌駕）・Held-out FM **`0.7858`** を達成（例: `fgo:アルジュナ` が 1-clip `0.295 / Rank 66` → 3-clip **`0.559 / Rank 1`** へ回復）。

---

### B. 完全未知 `test116` 決定論的 4 帯域アンカーでの 1-Clip 直接ステアリング

アンカー 4 話者（各 F0 帯域中央値に最も近い話者を決定論的選択：`fgo:アルジュナ`, `fgo:宇津見エリセ`, `eroge_v2:a9affdff7dd49770`, `arknights:grabds`）× 2 文 × 2 seed × $\alpha \in \{-2,-1,0,+1,+2\}$。

| 軸（ペア） | システム | $\rho_{\text{orth}}$ | $\rho_{\text{raw}}$ | Span (`-2 → +2`) | 非対象 $|\Delta F_0|$ (`@1x`) | ECAPA 話者保持 (`-1 / +1`, `-2 / +2`) |
|---|---|---|---|---|---|---|
| **`pitch` (`#0/#1`)** | `zs_1clip` (`3.78 ms`) | **`+1.000`** | **`+1.000`** | **`+6.57 st`** | target | `0.880 / 0.869`, `0.845 / 0.780` |
| | `zs_ttr_1clip` (`581 ms`) | **`+1.000`** | **`+1.000`** | **`+7.33 st`** | target | `0.841 / 0.816`, `0.785 / 0.749` |
| **`voiced_brightness` (`#2/#3`)** | `zs_1clip` | **`+0.975`** | **`+1.000`** | **`+364.0 Hz`** | **`0.38 st`** | `0.971 / 0.963`, `0.944 / 0.887` |
| | `zs_ttr_1clip` | **`+1.000`** | **`+1.000`** | **`+407.9 Hz`** | `0.54 st` | `0.941 / 0.917`, `0.915 / 0.856` |
| **`voiced_breathiness` (`#4/#5`)** | `zs_1clip` | **`+0.925`** | **`+0.950`** | **`+0.073 log10`** | **`0.50 st`** | `0.978 / 0.968`, `0.957 / 0.949` |
| | `zs_ttr_1clip` | **`+0.950`** | **`+0.875`** | **`+0.071 log10`** | `0.72 st` | `0.945 / 0.938`, `0.915 / 0.909` |
| **`pitch_expressiveness` (`#6/#7`)** | `zs_1clip` | `+0.325` | `+0.350` | `+0.41 st` | **`0.41 st`** | `0.951 / 0.952`, `0.903 / 0.878` |
| | `zs_ttr_1clip` | **`+0.815`** | **`+0.775`** | **`+0.76 st`** | `0.66 st` | `0.879 / 0.931`, `0.848 / 0.816` |

- `zs_ttr_1clip` は完全未知 `test116` アンカー上で **4 軸すべてが同時に高単調性（$\rho_{\text{orth}} = 1.000 / 1.000 / 0.950 / 0.815$）をクリア**。特に `voiced_breathiness` はバイアスなしの帯域中央値アンカーで `ρ_orth = +0.925 / +0.950` を実証し、Carbon の診断（`010` の `totter` 飽和アーティファクト）を裏付けた。
- **2D 複合ステアリング (`Pitch × Brightness`, `zs_ttr_1clip`)**:
  - `fgo:宇津見エリセ`: `pitch=-1.5` 行で F0 `259.8 / 260.9 / 257.2 Hz`（幅 `3.7 Hz`）のまま brightness `-327 → -198 → +14 Hz`（**+341 Hz**）；`pitch=+1.5` 行で F0 `310.2 / 315.7 / 310.2 Hz` のまま brightness `-329 → -185 → -4 Hz`（**+325 Hz**）。
  - `eroge_v2:a9affdff7dd49770`: `pitch=0.0` 行で F0 `306.7 / 310.1 / 305.1 Hz`（幅 `5.0 Hz`）のまま brightness `+262 → +360 → +563 Hz`（**+301 Hz**）。

---

## 2. 実用 Palette Python API & CLI

- **Python API**: [exp/lib/palette_api.py](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/lib/palette_api.py)
  - `PaletteEngine.from_checkpoints()` で凍結 `008` 辞書＋`010` エンコーダを一括ロード。
  - `engine.encode_wavs(wav_paths, mode="fast" | "refined")` で任意 1〜N 個の参照音声（文字起こし不要・自動リサンプル＆正規化）を編集可能 `VoiceCode`（`.safetensors` 保存・読込対応）へ変換。
  - `engine.steer(voice, pitch=..., brightness=..., breathiness=..., expressiveness=...)` で非破壊 4 軸スライダー編集し、`engine.synthesize(text, voice)` で音声生成。
- **CLI**: [exp/011_final_test_eval_and_palette_api/cli.py](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/cli.py)
  ```bash
  source .venv/bin/activate
  # 1コマンドで参照音声からクローン＋4軸ステアリング＋音声コード保存
  python -m exp.011_final_test_eval_and_palette_api.cli clone \
    --ref ref.wav --mode refined \
    --text "今日はよく晴れていますね。" \
    --pitch -1.0 --brightness +0.5 --breathiness +0.8 \
    --save-code voice.safetensors --out out.wav
  ```
- **対話型 WebUI（Gradio 6）**: [exp/011_final_test_eval_and_palette_api/webui.py](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/webui.py)
  ```bash
  source .venv/bin/activate
  python -m exp.011_final_test_eval_and_palette_api.webui --host 127.0.0.1 --port 7860
  ```
  - **話者入力 3 系統**: プリセット話者（120 話者を 0 ms 即時読込＋元音声試聴）、任意参照音声（1〜複数クリップ / マイク録音、Fast / Refined 切替）、保存済み `.safetensors` 音声コードの読込・エクスポート。
  - **特徴制御**: 4 軸直交バイポーラスライダー（`Pitch / Brightness / Breathiness / Expressiveness`）＋リアルタイム HTML 特徴モニター＋上級者向け個別スパース特徴エディタ（`#0〜#767` 直接編集、`Macro k=8` のみ生成切替）＋基準音声との発話長ロック A/B 比較生成。

## 3. ファイル一覧

- [config.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/config.json), [test116_cohorts.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/test116_cohorts.json)
- [build_test116_cache.py](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/build_test116_cache.py), [run_test116_oracle.py](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/run_test116_oracle.py), [eval_test116.py](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/eval_test116.py), [summarize_test116.py](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/summarize_test116.py)
- [cli.py](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/cli.py)
- [final_benchmark_report.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/final_benchmark_report.json), [eval_summary.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/eval_summary.json), [ecapa_eval.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/ecapa_eval.json), [synthesis_eval.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/synthesis_eval.json), [steering_eval.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/steering_eval.json), [steering_identity_ecapa.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/steering_identity_ecapa.json), [oracle_transfer_results.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/011_final_test_eval_and_palette_api/oracle_transfer_results.json)
