# exp/003_refined_bottleneck_and_knn_mixup_flow

## 1. 実験の目的と変更点

`exp/002_aligned_bottleneck_and_flow_prior` では `CanonicalSpeakerBottleneck` + F0 均等 Prior により F0 全 4 帯域カバーと `UttGap = +0.3559` を達成した一方、以下の 2 課題が残っていた：
1. **Stage 1 の未収束と初期幾何**: ランダム初期化 `N(0, 0.1)` + 3,000 steps（72,000 samples、`>280Hz` 582 キャラは平均 ~31 回更新のみ）で Val RF Loss が下降途中だった。
2. **P3 Flow Prior の部分暗記**: `smooth_nn_frac=0.20` + 大容量 MLP (`width=384, 5 blocks, 10k steps`) により `Latent NN1 = 0.609`、`Top-1 Train ECAPA Cos = 0.5995 (Max 0.8158)` と一部シードが訓練話者へ接近した。

本実験では以下を実装・検証し、**「高一貫性・高多様性」と「高新規性・非暗記」のパレート最適**および実用推論 CLI を構築した：
- **Stage 1 改良 (`model_sref.py`, `train_stage1.py`)**:
  - **Refiner-PCA64 幾何ウォームスタート**: `sae_split="train"` 全 928 キャラの `utterance_split="train"` 連結参照 latent（`625..750` frames）から `ReferenceLatentEncoder` masked mean (768-d) を抽出（`train_refiner_mean768.npy`）、PCA-64 を計算して各成分標準化＋全体 RMS `0.25` で `char_codes.weight` を初期化（累積寄与率 EVR `0.8723`）。
  - **温度付き F0 バランス（`alpha = 0.7`）**: Stage 1 サンプリング重みを `w(c) ∝ (1 / n_band(c))^0.7`（`<160Hz: 19.7%`, `160-220Hz: 20.2%`, `220-280Hz: 24.7%`, `>280Hz: 35.4%`）とし、Stage 2 Prior 学習時に厳密な 4 帯域均等（各 25%）を適用。
  - **学習量 2 倍（約 144,000 samples）**: `lr_decoder=1.5e-3`, `lr_codes=8e-3`, cosine decay (`warmup=300`), `noise_std=0.08`, `l2_weight=5e-4` で計 `144,008` samples 学習（Step 0..2,500: `bs=32` / Step 2,501..4,786: `expandable_segments` + `bs=28` でメモリ断片化回避）。
- **Stage 2 4種 Prior 比較 (`prior_sref.py`, `train_priors.py`)**:
  - `P2_gmm_t1.0`: 4 帯域別対角 GMM（5 成分/帯域, `reg_covar=1e-3`, `T=1.0`）
  - `P3a_flow_smooth020`: Rectified Flow (`smooth_nn_frac=0.20, width=384, blocks=5, wd=1e-4, 10k steps`)
  - `P3b_flow_smooth050`: 正則化・平滑化拡大 Flow (`smooth_nn_frac=0.50, width=256, blocks=3, dropout=0.1, wd=1e-3, 8k steps`)
  - `P3c_knn_mixup_flow`: **同 F0 帯域内 kNN-Mixup Flow**（標準化 64-d 空間で同 F0 帯域の上位 $k=6$ 近傍を選択し $\lambda \sim \text{Beta}(2.0, 2.0)$ で補間 + `smooth_nn_frac=0.15` ノイズ, `width=256, blocks=3, dropout=0.1, wd=1e-3, 8k steps`）

**必須制約の遵守**:
- `irodori_tts/` 本体コード変更なし、`Irodori-TTS-v4.1-Small` 重み完全凍結。
- 学習は `sae_split="train"`（928 キャラ、`utterance_split="train"`）のみ使用。

---

## 2. Stage 1 学習曲線（`exp/002` との Val RF Loss 比較）

同一の held-out `utterance_split="validation"` 256 発話（4 帯域均等・固定時刻/ノイズグリッド）での推移：

| 累積 Step | 累積 Samples | `exp/003` Val RF | `exp/003` Val Dur | `exp/003` `tok0_rms` | `exp/003` `body_rms_mean` | `exp/003` `code_std` | 参考 `exp/002` Val RF (Step / Samples) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0 | 0 | 0.79287 | 0.00976 | 0.70636 | 0.70733 | 0.2500 | 0.79284 (0 / 0) |
| 500 | 16,000 | 0.77064 | 0.00685 | 0.60987 | 0.71985 | 0.2779 | 0.77718 (500 / 12k) |
| 1,000 | 32,000 | 0.76317 | 0.00646 | 0.60178 | 0.75809 | 0.3127 | 0.77225 (1,000 / 24k) |
| 1,500 | 48,000 | 0.75863 | 0.00628 | 0.62915 | 0.80888 | 0.3406 | 0.77099 (1,350 / 32.4k) |
| 2,000 | 64,000 | 0.75364 | 0.00549 | 0.66119 | 0.85386 | 0.3608 | — |
| 2,500 | 80,000 | 0.75153 | 0.00573 | 0.68227 | 0.88994 | 0.3737 | 0.75905 (2,850 / 68.4k) |
| 3,000 | 94,000 | 0.75010 | 0.00566 | 0.70416 | 0.91545 | 0.3822 | **0.75822** (3,000 / 72k, final) |
| 3,500 | 108,000 | 0.74880 | 0.00574 | 0.72561 | 0.93717 | 0.3870 | — |
| 4,000 | 122,000 | 0.74710 | 0.00582 | 0.73512 | 0.94996 | 0.3896 | — |
| 4,500 | 136,000 | 0.74643 | 0.00567 | 0.74566 | 0.95980 | 0.3909 | — |
| **4,786** | **144,008** | **0.74622** | **0.00562** | **0.75030** | **0.96415** | **0.3915** | — |

- Step 1,500（48k samples）時点で既に `exp/002` の最終値（Step 3,000, `0.75822`）に到達し、最終的に **`0.74622`**（低下幅 `-0.04665`、`exp/002` `-0.03462` 比 +34.7%）まで改善した。
- `bs=28` 再開時の実測バッチ比率は `<160Hz: 0.1941 / 160-220Hz: 0.1997 / 220-280Hz: 0.2476 / >280Hz: 0.3586`（目標 $\alpha=0.7$ と一致）、Peak VRAM `10.79 GB`（Steps 0..2,500 は `bs=32` で `12.17 GB`）。

---

## 3. Stage 2 Prior 学習と潜在空間 NN 診断

Stage 1 最終チェックポイントの 928 訓練コード（訓練コード間 NN1 平均距離 `2.9429`, `NN1/NN2 = 0.9275`）上で 4 種 Prior を構築・学習：

| Prior | 学習設定 | Final Flow MSE | $\sigma_{\text{smooth}}$ | Eval-16 Latent NN1 Mean (Min) | Eval-16 `NN1/NN2` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `P2_gmm_t1.0` | 4帯域別対角 GMM (5成分/帯域) | — | — | **3.5781** (2.7807) | **0.9836** |
| `P3a_flow_smooth020` | `w=384, b=5, drop=0.0, wd=1e-4, 10k` | 0.78941 | 0.17419 | 0.8595 (0.4808) | 0.2936 |
| `P3b_flow_smooth050` | `w=256, b=3, drop=0.1, wd=1e-3, 8k` | 1.34266 | 0.43547 | 2.6115 (1.2221) | 0.7676 |
| `P3c_knn_mixup_flow` (`t=1.0`) | `k=6 intra-band Beta(2,2), w=256, b=3, 8k` | 0.88243 | 0.13064 | **1.9684** (0.6888) | **0.7136** |
| `P3c_knn_mixup_flow` (`t=0.9`) | 同上 (`T=0.9` サンプリング) | 0.88243 | 0.13064 | **1.8851** (0.6467) | **0.7074** |

- `P3a` は `NN1/NN2 = 0.2936` と単一訓練点に強く張り付く一方、`P3c_knn_mixup_flow` は `NN1 = 1.9684`, `NN1/NN2 = 0.7136` と訓練点ペアの中間領域に健全に分布した。

---

## 4. `exp/001` / `exp/002` / `exp/003` 横並び定量比較表

評価条件は全世代で同一（16 固定シード × 4 文 = 64 発話、SpeechBrain ECAPA-TDNN 192-d、`librosa.yin` F0、Audio Health；`unseen32` のみ新規 32 シード × 2 文 = 64 発話）。

| Gen | Condition | Fail | Dur(s) | ECAPA Same | CrossDiffText | **UttGap** | **Proto@1** | **Utt@1** | F0 Med (IQR) Hz | F0 帯域 `<160 / 160-220 / 220-280 / >280` | **Novelty Top-1 ECAPA (Mean / Max)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `exp001` | `no_ref` | 0.000 | 6.02 | 0.2333 | 0.2287 | +0.0046 | 0.078 | 0.016 | 214.3 (54.3) | 0.06 / 0.56 / 0.38 / 0.00 | — |
| `exp001` | `L3_k32_sphere_s1.0` | 0.000 | 5.99 | 0.5085 | 0.3316 | +0.1769 | 0.578 | 0.203 | 309.2 (63.8) | 0.00 / 0.12 / 0.19 / 0.69 | — |
| `exp001` | `diag_L3_k32_oracle` | 0.000 | 5.82 | 0.5228 | 0.2309 | +0.2920 | 0.734 | 0.484 | 279.7 (110.4) | 0.12 / 0.19 / 0.19 / 0.50 | — |
| `exp001` | `full_ref` (Ceiling) | 0.000 | 5.82 | 0.6018 | **0.1940** | +0.4078 | 0.922 | 0.828 | 261.8 (86.8) | 0.12 / 0.12 / 0.31 / 0.44 | — |
| `exp001` | `real_audio` | 0.016 | 5.04 | 0.5064 | 0.1687 | +0.3377 | 0.875 | 0.828 | 237.7 (121.4) | 0.25 / 0.00 / 0.44 / 0.31 | — |
| `exp002` | `stage1_train_recon` | 0.000 | 5.79 | 0.5745 | 0.2646 | +0.3099 | 0.703 | 0.531 | 206.1 (126.0) | 0.31 / 0.25 / 0.19 / 0.25 | — |
| `exp002` | `P1_f0_balanced_sphere` | 0.000 | 5.65 | 0.5472 | 0.2505 | +0.2967 | 0.719 | 0.531 | 241.1 (84.5) | 0.19 / 0.25 / 0.38 / 0.19 | **0.3438** / **0.5748** |
| `exp002` | `P2_f0_balanced_gmm_t1.0` | 0.000 | 5.90 | 0.5846 | 0.2577 | +0.3269 | 0.703 | 0.562 | 226.0 (140.3) | 0.44 / 0.06 / 0.25 / 0.25 | 0.3608 / 0.6931 |
| `exp002` | `P3_f0_balanced_flow_t1.0` | 0.000 | 5.91 | 0.5850 | 0.2291 | +0.3559 | 0.766 | 0.594 | 186.2 (83.8) | 0.38 / 0.25 / 0.19 / 0.19 | 0.5995 / 0.8158 |
| `exp003` | `stage1_train_recon` | 0.000 | 5.84 | 0.6211 | 0.2138 | **+0.4073** | **0.969** | **0.859** | 208.0 (129.8) | 0.31 / 0.25 / 0.12 / 0.31 | — |
| **`exp003`** | **`P2_gmm_t1.0` (Best)** | **0.000** | 5.83 | **0.6639** | 0.2279 | **+0.4360** | **0.984** | **0.938** | 224.2 (94.8) | **0.25 / 0.19 / 0.38 / 0.19** | **0.3663** / **0.6403** |
| `exp003` | `P3a_flow_smooth020_t1.0` | 0.000 | 5.63 | 0.6364 | 0.2058 | +0.4306 | 0.969 | 0.953 | 176.1 (97.8) | 0.31 / 0.38 / 0.12 / 0.19 | 0.6997 / 0.8516 |
| `exp003` | `P3b_flow_smooth050_t1.0` | 0.000 | 5.71 | 0.6154 | 0.2128 | +0.4026 | 0.984 | 0.953 | 216.9 (85.8) | 0.25 / 0.25 / 0.38 / 0.12 | 0.5394 / 0.8409 |
| `exp003` | `P3c_knn_mixup_flow_t0.9` | 0.000 | 5.74 | 0.6557 | 0.2129 | **+0.4428** | **1.000** | **0.984** | 209.6 (144.0) | 0.31 / 0.25 / 0.19 / 0.25 | 0.6359 / 0.8298 |
| `exp003` | `P3c_knn_mixup_flow_t1.0` | 0.000 | 5.70 | 0.6602 | 0.2231 | +0.4371 | 0.984 | 0.969 | 209.4 (111.5) | 0.31 / 0.25 / 0.25 / 0.19 | 0.6609 / 0.8179 |
| `exp003` | `unseen32_P2_gmm_t1.0` (32-way) | 0.000 | 5.05 | 0.5736 | 0.2302 | +0.3433 | 0.766 | 0.422 | 286.9 (123.3) | 0.09 / 0.19 / 0.19 / 0.53 | **0.3739** / **0.6772** |

---

## 5. パレート分析と主要知見

1. **Stage 1 幾何ウォームスタート＋拡張学習の劇的効果**:
   - `stage1_train_recon` が `UttGap: +0.3099 -> +0.4073`、`Proto@1: 0.703 -> 0.969`、`Utt@1: 0.531 -> 0.859` へと跳躍し、**64 次元ボトルネックでありながら実音声リファレンス上限 `full_ref` (`+0.4078`, `0.922`, `0.828`) に到達・凌駕**した。
2. **`P2_gmm_t1.0` が目標パレート領域を完全達成（Best Sref Model に選定）**:
   - Refiner-PCA64 で整列・平滑化された Stage 1 空間上では、シンプルな 4 帯域対角 GMM (`P2_gmm_t1.0`) でも空間から外れることなく **`UttGap = +0.4360`**（目標 `>= +0.35`）、**`Proto@1 = 0.984`**（63/64、目標 `>= 0.78`）、**`Utt@1 = 0.938`**、**`Fail = 0.000`**、F0 4 帯域 **`0.25 / 0.19 / 0.38 / 0.19`** を達成。
   - 同時に **`Top-1 Train ECAPA Cos Mean = 0.3663` (`Max = 0.6403`)**、`Latent NN1 = 3.578` (`NN1/NN2 = 0.9836`) と目標（`Mean < 0.48`, `Max < 0.72`）を大きくクリアし、完全新規な話者を生成する。
3. **`P3c_knn_mixup_flow` の挙動と示唆**:
   - `P3c_knn_mixup_flow_t0.9` は **`Proto@1 = 1.000` (64/64 = 100%)**, **`UttGap = +0.4428`** を記録し、`P3a` 比で潜在空間の張り付きを大幅に緩和した（`NN1: 0.8595 -> 1.9684`, `NN1/NN2: 0.2936 -> 0.7136`）。
   - しかし、Refiner-PCA64 ウォームスタート後の潜在空間は元々似た声質のキャラが近接しているため、同帯域の上位 $k=6$ 近傍同士を補間しても音響的（ECAPA 的）には近傍話者群の近くに留まり、`Top-1 Train ECAPA Cos = 0.6359..0.6609 (Max 0.82-0.83)` となった。結果として、**新規話者生成用途では `P2_gmm_t1.0` がパレート最適**、**訓練多様体に極めて忠実かつ 100% 識別可能な話者サンプリングには `P3c_knn_mixup_flow` が最良**という明確な棲み分けが得られた。

---

## 6. 32 新規シード検証・スモーク検証・アダプタ容量

- **32 新規シード検証 (`unseen32_P2_gmm_t1.0`, `seed = 100000..100031` × 2 文 = 64 発話)**:
  - `Fail = 0.000`（64/64 健康、平均長 `5.049s`）、`ECAPA Same = 0.5736`、`CrossDiffText = 0.2302`、**`UttGap = +0.3433`**、**32-way `Proto@1 = 0.7656` (`Proto@3 = 0.9062`)**、`Utt@1 = 0.4219` (`Utt@3 = 0.7500`)。
  - F0 範囲 `134.6 .. 440.3 Hz`（IQR `123.3 Hz`）、4 帯域比率 `0.094 / 0.188 / 0.188 / 0.531`。
  - Novelty: `Latent NN1 = 3.4136` (Min `2.7555`, `NN1/NN2 = 0.9796`), **`Top-1 Train ECAPA Cos Mean = 0.3739` (`Max = 0.6772`)** — 全 32 シードで暗記ゼロ。
- **拡張性スモーク検証 (`P2_gmm_t1.0`)**:
  - **キャプション共存 (`seed 1337`)**: 空キャプション比 ECAPA cos `0.9518`（`落ち着いた低いトーンでゆっくり話す`: `4.88s -> 5.04s`, `250.0 -> 242.8 Hz`）および `0.9228`（`明るく元気いっぱいに楽しそうに話す`: `4.88s -> 4.76s`）と極めて高い話者保持率。
  - **シードブレンド (`seed 9001 [104.4Hz] <-> seed 777 [372.4Hz]`)**: `alpha = 0.5` は健康に合成され（`dur = 5.32s`, `cos_to_low = 0.6848`）、両端の低音側特徴が強く出た。
- **推論専用アダプタ容量**:
  - `decoder_only.pt`（`char_codes.weight` 除外）: **`98.336 MB`**
  - `P2_gmm.npz`（Best Prior）: **`0.013 MB`** → **推論専用合計 `98.349 MB`**
  - （参考: `P3c_knn_mixup_flow.pt` `3.535 MB` 併用時 `101.871 MB`、`P3a_flow_smooth020.pt` `12.256 MB`）

---

## 7. 単発推論 CLI (`infer_sref.py`) 使用例

```bash
# 1. デフォルト Best Prior (gmm) + シード指定
.venv/bin/python exp/003_refined_bottleneck_and_knn_mixup_flow/infer_sref.py \
  --sref-seed 12345 \
  --text "こんにちは、これは話者埋め込み空間のテスト音声です。" \
  --output-wav outputs/003_refined_bottleneck_and_knn_mixup_flow/audio/cli_demo_seed12345.wav

# 2. ブレンド + キャプション + kNN-Mixup Flow Prior 指定
.venv/bin/python exp/003_refined_bottleneck_and_knn_mixup_flow/infer_sref.py \
  --blend 256:0.5,4096:0.5 \
  --text "二つの声を滑らかにブレンドして話します。" \
  --caption "明るく楽しそうに話す" \
  --prior knn_mixup_flow \
  --output-wav outputs/003_refined_bottleneck_and_knn_mixup_flow/audio/cli_demo_blend_knn.wav
```

---

## 8. 試聴レビュー用音声パス

すべて `/home/plat/WDC20/Documents/python/Irodori-TTS-sref/outputs/003_refined_bottleneck_and_knn_mixup_flow/audio/` 配下：

- **Best Prior (`P2_gmm_t1.0`) 16 固定シード代表例**:
  - 低音男性 (`seed 9001`, F0 `108.6 Hz`, `same_cos=0.7813`, `top1_ecapa=0.5539`): `P2_gmm_t1.0/seed_9001_text_0.wav` .. `text_3.wav`
  - 超新規低音 (`seed 123`, F0 `121.4 Hz`, `same_cos=0.7518`, `top1_ecapa=0.1340`): `P2_gmm_t1.0/seed_123_text_0.wav` .. `text_3.wav`
  - 中音 (`seed 1337`, F0 `225.3 Hz`, `same_cos=0.6348`, `top1_ecapa=0.1594`): `P2_gmm_t1.0/seed_1337_text_0.wav` .. `text_3.wav`
  - 高音女性 (`seed 777`, F0 `329.1 Hz`, `same_cos=0.6510`, `top1_ecapa=0.4738`): `P2_gmm_t1.0/seed_777_text_0.wav` .. `text_3.wav`
- **32 新規シード (`unseen32_P2_gmm_t1.0`) 代表例・ワースト例**:
  - 低音 (`seed 100021`, F0 `134.6 Hz`, `same_cos=0.6128`, `top1_ecapa=0.0875`): `unseen32_P2_gmm_t1.0/seed_100021_text_0.wav`, `text_1.wav`
  - 中音・一貫性ワースト (`seed 100022`, F0 `288.0 Hz`, `same_cos=0.3300`, `top1_ecapa=0.2418`): `unseen32_P2_gmm_t1.0/seed_100022_text_0.wav`, `text_1.wav`
  - 高音 (`seed 100028`, F0 `440.3 Hz`, `same_cos=0.4300`, `top1_ecapa=0.4918`): `unseen32_P2_gmm_t1.0/seed_100028_text_0.wav`, `text_1.wav`
  - 一貫性ベスト (`seed 100026`, F0 `221.9 Hz`, `same_cos=0.7202`, `top1_ecapa=0.2384`): `unseen32_P2_gmm_t1.0/seed_100026_text_0.wav`, `text_1.wav`
- **CLI デモ音声**:
  - `cli_demo_seed12345.wav` (`--sref-seed 12345`, `gmm`, `4.92s`)
  - `cli_demo_blend_knn.wav` (`--blend 256:0.5,4096:0.5 --caption "明るく楽しそうに話す" --prior knn_mixup_flow`, `3.64s`)
- **比較参考 (`P3c_knn_mixup_flow_t1.0`)**:
  - `P3c_knn_mixup_flow_t1.0/seed_256_text_0.wav`, `seed_1337_text_0.wav`, `seed_4096_text_0.wav`

---

## 9. 専用 Gradio WebUI (`gradio_app_sref.py`)

`Gradio 6.6.0` 対応の専用 WebUI をルート直下 `gradio_app_sref.py` に実装した（デフォルトポート `7862`、`outputs/sref_webui/` に生成音声とお気に入り `favorites.json` を保存）。

### 主な機能
1. **共通スレッドセーフランタイムキャッシュ**: Base `Irodori-TTS-v4.1-Small` (`bf16`) + `DACVAECodec` (`fp32`) + `CanonicalSpeakerBottleneck` + Prior をキャッシュし、2 回目以降の推論で再ロードしない（上部の `⚙️ モデル・ランタイム設定` から `Check Runtime` / `Load Runtime` / `Clear Cache` 可能）。
2. **Tab 1 (`🎙️ Sref 音声合成`)**: シード指定・🎲 ランダムシード・Prior (`gmm` / `knn_mixup_flow` / `flow_smooth050` / `flow_smooth020`)・Temperature・⭐ お気に入り管理 (`outputs/sref_webui/favorites.json`、初回は検証済み 5 シードを自動プリセット)・絵文字パレット・キャプションプリセット・詳細推論パラメータ・推定 F0 Hz / 帯域表示。
3. **Tab 2 (`🎲 シードガチャ`)**: 2〜12 個のランダムまたは連番シードを一括生成・聴き比べし、ワンクリックで Tab 1 へ採用またはお気に入り保存。
4. **Tab 3 (`🎛️ ボイスブレンド`)**: 2〜3 シードの重み付き補間（`α` + 任意 `Seed C`）の単発生成および `A / Blend / B` 3 点比較生成。

### 起動コマンド例

```bash
# 標準起動 (http://127.0.0.1:7862)
.venv/bin/python gradio_app_sref.py

# 起動時にベースモデル＋デフォルト gmm Prior を事前ロード
.venv/bin/python gradio_app_sref.py --preload

# ポート・ホスト指定
.venv/bin/python gradio_app_sref.py --server-name 0.0.0.0 --server-port 7862
```

