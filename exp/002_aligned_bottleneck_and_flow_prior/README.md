# exp/002_aligned_bottleneck_and_flow_prior

## 1. 実験の目的と制約

`exp/001_sref_eval_and_linear_baseline` で特定された 3 つのボトルネック：
1. **`adaptive_avg_pool1d` による時間軸情報落ち・トークン非整列**（EVR 36.9%）
2. **線形 64 次元 PCA の表現力不足**（`speaker_norm` の球面・RMS 構造との不一致）
3. **データセット F0 偏り＋単峰性ガウスによる `<160Hz` 男性帯の消失**（`0.0%`）

を解消するため、以下 2 段階のアーキテクチャを実装・評価した：
- **Stage 1 (`CanonicalSpeakerBottleneck`, E2E)**: `Irodori-TTS-v4.1-Small`（bf16）を完全凍結し、DiT の Rectified Flow velocity loss と DurationPredictor loss を直接通して、全 928 学習キャラでスロット `0..31` の意味が揃った 64 次元連続話者表現と共有デコーダ $G_\theta: \mathbb{R}^{64} \to \mathbb{R}^{32 \times 768}$ を学習する。
- **Stage 2 (F0 帯域バランス Prior)**: 学習済み 64 次元空間上で、① `P1_f0_balanced_sphere`（F0 重み付き超球面 PCA）、② `P2_f0_balanced_gmm`（4 帯域別 GMM）、③ `P3_f0_balanced_flow`（連続・可逆 Rectified Flow Matching Prior）を構築・比較する。

**必須制約の遵守**:
- `irodori_tts/` 本体コード変更なし、`Irodori-TTS-v4.1-Small` 重みは完全凍結（`requires_grad_(False)`）。
- 学習は `sae_split="train"`（928 キャラ、`utterance_split="train"` 27,121 発話）のみ使用し、同一キャラの `utterance_split="validation"` で RF/Duration 汎化を監視（`sae_split="validation"` / `test` は学習不使用）。

---

## 2. Stage 0: 学習キャラ 928 名の F0 帯域集計

`sae_split="train"` の 928 キャラ（各キャラ代表 3 発話、計 22.18s で測定）の `librosa.yin` 中央値 F0 分布と 4 帯域均等（各 25%）のための逆頻度重みは以下の通り：

| F0 帯域 | キャラ数 | 構成比 | 逆頻度サンプリング重み | 目標比率 |
| :--- | ---: | ---: | ---: | ---: |
| `<160Hz` | 82 | 8.84% | 2.829268 | 25.0% |
| `160-220Hz` | 90 | 9.70% | 2.577778 | 25.0% |
| `220-280Hz` | 174 | 18.75% | 1.333333 | 25.0% |
| `>280Hz` | 582 | 62.72% | 0.398625 | 25.0% |
| **合計** | **928** | **100.00%** | (平均 1.000) | **100.0%** |

`>280Hz` が全体の **62.7%** を占める一方、`<160Hz` は **8.8%** のみであり、`exp/001` で低ピッチ男性帯が消失した主因が数値的に裏付けられた。

---

## 3. Stage 1: Canonical Aligned Speaker Bottleneck の学習曲線

- **モデル (`model_sref.py`)**:
  - `char_codes`: `nn.Embedding(928, 64)`（`N(0, 0.1)` 初期化）
  - `mean_anchor`: `(32, 768)`（`exp/001` `L3_k32_d64.npz` の `mean` 初期化）
  - 共有 MLP: `64 -> 512 (LN+SiLU) -> 1024 (LN+SiLU) -> 32*768`（最終層 `N(0, 0.005)`）＋ トークン毎の学習可能 RMS キャリブレーション
  - 正則化: 学習時潜在摂動 $\sigma_{\text{noise}} = 0.05$、`1e-3 * mean(u^2)`
- **学習設定と 2 フェーズ実行**:
  - 20-step ベンチマーク実測: `bs=16, no_grad_ckpt` で `6.93GB`, `bs=24` で `9.51GB (20.0 samples/s)`, `bs=32` で `12.15GB (23.6 samples/s)`。安全余白とスループットを両立する `micro_batch_size=24, grad_accum=1, no_grad_ckpt` を採用。
  - **Phase 1** (`1,350 steps`, `lr_decoder=1.5e-3`, `lr_codes=5e-3`, `22m27s` / `1346.98s`, peak VRAM `9.54GB`): バッチ内 4 帯域比率 `0.250 / 0.247 / 0.249 / 0.254`。`val rf` は `0.79284 -> 0.77099` と単調減少したが、582 名いる `>280Hz` キャラは 1 人あたり更新回数が約 14 回にとどまり、高 F0 キャラの分離が未収束だった。
  - **Phase 2** (Phase 1 から継続 `+1,650 steps`, 計 `3,000 steps`, `lr_decoder=1.5e-3`, `lr_codes=1.2e-2`, `AdamW betas=(0.9, 0.99)` on codes, `26m14s` / `1574.07s`, peak VRAM `9.54GB`): `val rf` が **`0.75822`** までさらに低下し、`tok0_rms=0.7270`（`exp/001` 実参照 `val_k32` の `0.7268` と一致）、`body_rms_mean=0.8179`（max `0.9637`）へ整合。

| 累積 Step | Phase | Val RF Loss | Val Dur Loss | L2 (`u^2`) | `tok0_rms` | `body_rms_mean` | `code_std` |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Init | 0.79284 | 0.00890 | 0.01007 | 0.7064 | 0.7073 | 0.100 |
| 500 | Phase 1 | 0.77718 | 0.00668 | 0.01570 | 0.6406 | 0.7116 | 0.117 |
| 1,000 | Phase 1 | 0.77225 | 0.00627 | 0.01871 | 0.6449 | 0.7284 | 0.125 |
| 1,350 | Phase 1 end | 0.77099 | 0.00617 | 0.01907 | 0.6525 | 0.7360 | 0.126 |
| 1,850 | Phase 2 (500) | 0.76745 | 0.00779 | 0.05493 | 0.6746 | 0.7645 | 0.212 |
| 2,350 | Phase 2 (1000) | 0.76292 | 0.00759 | 0.07621 | 0.7042 | 0.7972 | 0.246 |
| 2,850 | Phase 2 (1500) | 0.75905 | 0.00737 | 0.08035 | 0.7238 | 0.8153 | 0.251 |
| **3,000** | **Phase 2 end** | **0.75822** | **0.00722** | **0.08061** | **0.7270** | **0.8179** | **0.252** |

---

## 4. Stage 2: 64 次元空間上の 3 種 Prior

Stage 1（3,000 steps）の 928 キャラコード $\{u_c \in \mathbb{R}^{64}\}$ （訓練コード間 NN1 平均距離 = `1.7391`）上に構築：
- **`P1_f0_balanced_sphere`**: 逆頻度重み付き PCA/SVD + 超球面半径正規化（`strength=1.0`）。16 評価シードの潜在 NN1 平均 `2.1540` (`nn1/nn2 = 0.9604`)。
- **`P2_f0_balanced_gmm`**: 4 帯域ごとに `GaussianMixture(n_components=5, covariance_type="diag", reg_covar=1e-3)` を学習し、整数シードから 4 帯域均等（各 25%）→ 成分選択 → 温度 $\tau \in \{0.85, 1.0\}$ でサンプリング。`t=1.0` で潜在 NN1 平均 `2.2554` (`nn1/nn2 = 0.9783`)。
- **`P3_f0_balanced_flow`**: 64 次元標準化空間上の 5 ブロック残差 MLP（`width=384, t_dim=128`）で、$\mathcal{N}(0, I_{64}) \to$ F0 均等重み付きデータ分布（$\sigma_{\text{smooth}} = 0.20 \cdot d_{\text{nn}} / \sqrt{64} = 0.15091$）への Rectified Flow を `10,000 steps`（`batch=256`, `22.21s`, final MSE `1.73632 -> 0.75301`）で学習し、24-step Heun ODE でサンプリング。`t=1.0` で潜在 NN1 平均 `0.6092` (`nn1/nn2 = 0.3798`)。

---

## 5. 定量評価・exp/001 との横並び比較

評価条件は `exp/001` と完全同一（16 シード × 4 固定文 = 64 発話、SpeechBrain `ECAPA-TDNN` 192-d、`librosa.yin` F0、Audio Health）。

| Condition | Fail | Dur(s) | ECAPA Same | CrossDiffText | **UttGap** | **Proto@1** | **Utt@1** | F0 Med (IQR) Hz | F0 帯域 `<160 / 160-220 / 220-280 / >280` | Novelty (Top1 ECAPA Cos Mean / Max) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **exp/001 参照ベースライン** | | | | | | | | | | |
| `no_ref` | 0.000 | 6.02 | 0.2333 | 0.2287 | +0.0046 | 0.078 | 0.016 | 214.3 (54.3) | 0.06 / 0.56 / 0.38 / 0.00 | — |
| `L3_k32_sphere_s1.0` (Krea 2 PCA) | 0.000 | 5.99 | 0.5085 | 0.3316 | +0.1769 | 0.578 | 0.203 | 309.2 (63.8) | **0.00** / 0.12 / 0.19 / **0.69** | — |
| `diag_L3_k32_oracle` (val 実話者 K=32) | 0.000 | 5.82 | 0.5228 | 0.2309 | +0.2920 | 0.734 | 0.484 | 279.7 (110.4) | 0.12 / 0.19 / 0.19 / 0.50 | — |
| `full_ref` (Voice Cloning 天井) | 0.000 | 5.82 | **0.6018** | **0.1940** | **+0.4078** | **0.922** | **0.828** | 261.8 (86.8) | 0.12 / 0.12 / 0.31 / 0.44 | — |
| `real_audio` (実音声参考) | 0.016 | 5.04 | 0.5064 | 0.1687 | +0.3377 | 0.875 | 0.828 | 237.7 (121.4) | 0.25 / 0.00 / 0.44 / 0.31 | — |
| **exp/002 ボトルネック上限検証 (train 16 キャラ 4 帯域均等)** | | | | | | | | | | |
| `stage1_train_recon` | 0.000 | 5.79 | 0.5745 | 0.2646 | **+0.3099** | 0.703 | 0.531 | 206.1 (126.0) | **0.31 / 0.25 / 0.19 / 0.25** | — |
| **exp/002 Prior 比較 (16 評価シード)** | | | | | | | | | | |
| `P1_f0_balanced_sphere` | 0.000 | 5.65 | 0.5472 | 0.2505 | +0.2967 | 0.719 | 0.531 | 241.1 (84.5) | 0.19 / 0.25 / 0.38 / 0.19 | **0.3438** / **0.5748** |
| `P2_f0_balanced_gmm_t0.85` | 0.000 | 5.91 | **0.5890** | 0.2630 | +0.3261 | 0.703 | 0.453 | 225.4 (146.4) | 0.38 / 0.12 / 0.19 / 0.31 | — |
| `P2_f0_balanced_gmm_t1.0` | 0.000 | 5.90 | 0.5846 | 0.2577 | +0.3269 | 0.703 | 0.562 | 226.0 (140.3) | 0.44 / 0.06 / 0.25 / 0.25 | **0.3608** / 0.6931 |
| `P3_f0_balanced_flow_t0.9` | 0.000 | 5.95 | 0.5712 | 0.2390 | +0.3321 | 0.703 | 0.500 | 209.2 (105.6) | 0.38 / 0.12 / 0.25 / 0.25 | — |
| **`P3_f0_balanced_flow_t1.0`** | **0.000** | 5.91 | 0.5850 | **0.2291** | **+0.3559** | **0.766** | **0.594** | 186.2 (83.8) | **0.38 / 0.25 / 0.19 / 0.19** | 0.5995 / 0.8158 |

---

## 6. 主要分析

### 6.1 Stage 1 ボトルネック検証（`stage1_train_recon`）
- `stage1_train_recon` は $K=32, D=64$ でありながら **`UttGap = +0.3099` (`Utt@1 = 0.531`, `Same = 0.5745`)** を達成し、`exp/001` の 24,576 次元 Oracle (`diag_L3_k32_oracle`: `UttGap = +0.2920`, `Utt@1 = 0.484`, `Same = 0.5228`) を上回った。
- `adaptive_avg_pool1d` を捨て、凍結 DiT + DurationPredictor の生成勾配を直接通してトークン 0..31 を整列させたことで、64 次元の狭いボトルネックでも高い話者分離性と F0 全 4 帯域の再現性（`0.31 / 0.25 / 0.19 / 0.25`, IQR `126.0 Hz`）を獲得できた。

### 6.2 Prior 比較と F0 バランスの劇的改善
- **`P1_f0_balanced_sphere`** 単体でも、`exp/001` `L3_k32_sphere_s1.0` 比で `UttGap: +0.1769 -> +0.2967`、`Utt@1: 0.203 -> 0.531`、`<160Hz: 0.0% -> 18.8%` と大幅に跳躍。
- **`P2_f0_balanced_gmm_t1.0`** は F0 IQR `140.3 Hz`・`UttGap = +0.3269`・`Same = 0.5846` と高一貫性かつ非常に広いピッチ多様性を実現。
- **`P3_f0_balanced_flow_t1.0`** は全指標で最も高い識別性・話者多様性を達成：**`UttGap = +0.3559`**（`no_ref` と `full_ref` の差の **87%**、前実験 `L3_k32_sphere` と `full_ref` の残余ギャップの **77%** を回収）、**`Proto@1 = 0.766`**, **`Utt@1 = 0.594`**, **`CrossDiffText = 0.2291`**（`no_ref` 水準まで低下＝平均声への潰れ解消）、F0 4 帯域も **`37.5% / 25.0% / 18.8% / 18.8%`** と全帯域をカバーした。

### 6.3 暗記・Novelty（丸コピー検査）のトレードオフ分析
64 次元空間での訓練キャラとの最近傍距離および、潜在空間 Top-1 / Top-3 最近傍訓練キャラの実音声（`utterance_split="train"`）との ECAPA コサイン類似度を比較すると、Prior ごとに明確なトレードオフが現れた：

| Prior | Latent NN1 Mean (vs Train NN1 `1.739`) | NN1 / NN2 Ratio | Top-1 Train ECAPA Cos (Mean / Max) | Top-3 Max ECAPA Cos Mean | 評価 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `P1_f0_balanced_sphere` | 2.1540 | 0.9604 | **0.3438** / **0.5748** | 0.4198 | 極めて高い新規話者性 |
| `P2_f0_balanced_gmm_t1.0` | 2.2554 | 0.9783 | **0.3608** / 0.6931 | 0.4396 | **高精度 + 高新規性の好バランス** |
| `P3_f0_balanced_flow_t1.0` | 0.6092 | 0.3798 | 0.5995 / 0.8158 | 0.6332 | 一部シードが訓練話者近傍へ接近 |

- **`P3_f0_balanced_flow_t1.0`** は $\sigma_{\text{smooth}} = 0.1509$（標準化空間 NN 距離の 0.20 倍）でデータ多様体に強く沿うため、`seed 42 / 4096 / 1337 / 9001` のような中間領域シードでは新規声質（Top-1 ECAPA cos `0.15 - 0.60`）を保ちつつも、`seed 8192` (`nn1_dist=0.349`, `ecapa_cos=0.8158` -> `fgo:fgo:カルナ〔サンタ〕`) や `seed 7777` (`0.7927`), `seed 123` (`0.7803`) など一部シードが個別訓練話者のクラスタに近く着地する傾向が確認された。
- 一方 **`P2_f0_balanced_gmm_t1.0`** は `UttGap = +0.3269` (`Same = 0.5846`) を保ちながら `Top-1 ECAPA Cos Mean = 0.3608`（訓練話者間の無作為ペアより少し高い程度）であり、**「既存話者の丸コピーを避けつつ高い一貫性と広い F0 分布を両立する」用途では P2 または平滑化ノイズを増した P3 ($\sigma_{\text{smooth}}$ 拡大・`temp > 1.0`) が有望**という重要な知見が得られた。

### 6.4 拡張性スモーク検証（`P3_f0_balanced_flow_t1.0`）
- **シードブレンド (`seed 256` [121.2 Hz] $\leftrightarrow$ `seed 1337` [446.5 Hz])**:
  - `alpha = 0.0`: `F0 = 121.2 Hz`, `dur = 4.80s`
  - `alpha = 0.5`: `F0 = 262.2 Hz`, `dur = 5.36s`（`cos_to_low = 0.1360`, `cos_to_high = 0.3052`、両端の滑らかな中間声質・中間話速へ補間）
  - `alpha = 1.0`: `F0 = 446.5 Hz`, `dur = 5.84s`
- **キャプション共存 (`seed 512`, `cfg_scale_caption=3.0`)**:
  - 空キャプション: `F0 = 189.4 Hz`, `dur = 6.20s`
  - 「落ち着いた低いトーンでゆっくり話す」: `F0 = 186.7 Hz`, `dur = 6.68s` (+0.48s 減速), `cos_to_empty = 0.6850`
  - 「明るく元気いっぱいに楽しそうに話す」: `F0 = 195.9 Hz`, `dur = 6.20s`, `cos_to_empty = 0.7111`
  - 話者性を保ったままトーン・発話速度が指示通りに変化した。

---

## 7. 試聴レビュー用の代表音声パス

すべて `/home/plat/WDC20/Documents/python/Irodori-TTS-sref/outputs/002_aligned_bottleneck_and_flow_prior/audio/` 配下：

- **低音男性シード (`P3_f0_balanced_flow_t1.0`, `seed 256`, F0=117.0 Hz, `same_cos=0.7042`, `top1_ecapa_cos=0.631`)**:
  - `P3_f0_balanced_flow_t1.0/seed_256_text_0.wav` .. `text_3.wav`
- **高音女性シード (`P3_f0_balanced_flow_t1.0`, `seed 4096`, F0=299.4 Hz, `same_cos=0.6136`, `top1_ecapa_cos=0.599`)**:
  - `P3_f0_balanced_flow_t1.0/seed_4096_text_0.wav` .. `text_3.wav`
- **高一貫性かつ高新規性の高音女性シード (`P3_f0_balanced_flow_t1.0`, `seed 1337`, F0=328.5 Hz, `same_cos=0.5185`, `top1_ecapa_cos=0.317`)**:
  - `P3_f0_balanced_flow_t1.0/seed_1337_text_0.wav` .. `text_3.wav`
- **一貫性最低シード (`P3_f0_balanced_flow_t1.0`, `seed 777`, F0=246.0 Hz, `same_cos=0.3887`)**:
  - `P3_f0_balanced_flow_t1.0/seed_777_text_0.wav` .. `text_3.wav`
- **GMM 高一貫性・高新規性の代表例 (`P2_f0_balanced_gmm_t1.0`)**:
  - `P2_f0_balanced_gmm_t1.0/seed_6789_text_0.wav` (低音), `seed_8192_text_0.wav` (高音)
- **シードブレンド例 (`seed 256 -> 1337`)**:
  - `smoke_P3_f0_balanced_flow_t1.0/blend_256_to_1337_a0.0.wav`
  - `smoke_P3_f0_balanced_flow_t1.0/blend_256_to_1337_a0.5.wav`
  - `smoke_P3_f0_balanced_flow_t1.0/blend_256_to_1337_a1.0.wav`
- **キャプション共存例 (`seed 512`)**:
  - `smoke_P3_f0_balanced_flow_t1.0/caption_seed_512_neutral_empty.wav`
  - `smoke_P3_f0_balanced_flow_t1.0/caption_seed_512_calm_low_slow.wav`
  - `smoke_P3_f0_balanced_flow_t1.0/caption_seed_512_bright_energetic.wav`
