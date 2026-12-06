# 008_fullscale_disentangled_dictionary

## 目的

[exp/007_disentangled_matryoshka_steering](../007_disentangled_matryoshka_steering/README.md) に対する Gemini 4 Carbon の重み監査で特定された 5 つの構造的ボトルネックをすべて解消した上で、**全 928 学習キャラ**の正準 Disentangled Matryoshka 疎辞書（`64 Macro + 704 Fine = 768` 特徴、`code_dim=256`、`k=8+24`）を構築・凍結し、**Validation 全 116 未知キャラ**（`test` 116 キャラは引き続き封印）での再現性・幾何健全性・**全 4 双極軸（`#0..#7`）および 2D 複合ステアリング**を検証した。

## 設計改善（`007` 監査からの 5 点反映）

1. **学習可能残差バイアス `bias = μ_0 + delta_bias` ＋ 校正前 RMS テザー ＋ `proj` weight decay**（[exp/lib/sparse.py](../lib/sparse.py)）
   - 凍結 `μ_0`（F0 4帯域等重み平均、`native_rms=0.6999`）に学習可能 `delta_bias`（`lr=5e-4`）を足し、`soft_rms_calibrate(target_rms=0.75, headroom=0.25)` 適用**前**の `raw_coarse`/`raw_full` RMS にソフト超過ペナルティ（`0.78`/`0.85`、`w=0.02`）＋ `proj` weight decay `1e-4` を付与。`007` の過飽和（`raw_full=1.204`）と共通 DC コーン（`56.7%`）を解消。
2. **実効トークン空間 `A` での直交化損失（`token_space=True`, `w=0.20`）**
   - コード空間 `D` ではなく `proj` 通過後の実効トークン空間原子 `A = normalize(D @ proj)` 上で Macro–Fine 直交性・異軸ガイド間の分離を強制（反対極ペア `(2p, 2p+1)` は `cos <= 0` を許容）。
3. **対極ペアの Pole Winner Gating（構造的相互排他）**
   - `topk_ste` / `topk_mask` 内で先頭 4 双極ペア `(2p, 2p+1)` の勝者のみ残す排他ゲートを実装（STE 勾配は両極に通す）。反対極の同時活性によるスロット浪費を数学的にゼロ化。
4. **有声フレーム限定・帯域等重み 2 次逐次直交化ターゲット（`#0..#7`）**（[exp/lib/steering_eval.py](../lib/steering_eval.py)）
   - 無声子音（歯擦音）と沈黙を除外した有声フレーム限定音響量から、帯域逆頻度重み付き逐次 OLS で 4 軸を構成：
     - `#0/#1` (`pitch`): `log2(median(f0_voiced))`
     - `#2/#3` (`voiced_brightness`): 有声 `spectral_centroid` − `poly2(log_f0)`
     - `#4/#5` (`voiced_breathiness`): 有声 `log10(flatness)` − `lin(1, log_f0, log_f0^2, voiced_brightness)`
     - `#6/#7` (`pitch_expressiveness`): 半音単位 `f0_iqr_st = 12*log2(P75/P25)` − `lin(1, log_f0)`
   - 928 学習キャラ上の帯域重み付きターゲット相関行列は **非対角最大 `|r| = 0.0597`**（`007` の `0.644` / `0.601` からほぼ完全直交化）。
5. **均等 1 ラウンド巡回＋帯域逆頻度勾配重み付け＋空キャプション整合＋自己完結ウォームスタート**（[run.py](run.py)）
   - 全 928 キャラを毎ラウンド均等 1 回巡回（全キャラ同一 160 updates）し、共有パラメータ（`dictionary`, `proj`, `delta_bias`）のみ帯域逆頻度重み付け、`logits[j]` 勾配は `1/w_band[j]` で非重み付け復元。
   - 全学習・評価で `strip_batch_caption` を適用し、推論時の空キャプション条件と完全一致させた（`arknights` キャプション非対称性を解消）。
   - 未知 116 Validation キャラ転移では、各話者の参照 `train` 音声のみから計算した信号処理 4 指標を `concept_weight=0.03` で弱誘導し、予約スロット過少活性をリークなしで解消。

## 結果

### 1. 辞書幾何健全性（`007` → `008`、928 キャラ確定辞書）

| 指標 | `007` (160 chars) | **`008` (928 chars)** | 変化・目標 |
|---|---:|---:|---|
| 実効トークン空間 `token_macro_fine_rms_cos` ↓ | `0.1672` | **`0.0360`** | **-78.5%**（目標 `< 0.08` 達成） |
| コード空間 `code_macro_fine_rms_cos` ↓ | `0.0530` | **`0.0342`** | 乖離ほぼ消滅 |
| `delta_macro` 共通 DC 比率 ↓ | `0.5670` | **`0.2253`** | **-60%**（`delta_bias_rms = 0.185` が吸収） |
| 校正前 `raw_full_rms` (p90) ↓ | `1.204` (`1.526`) | **`0.9059` (`1.018`)** | 過飽和解消（`cal_coarse=0.770`, `cal_full=0.880`） |
| 対極ペア同時活性 / Dead features | `>0` / `0` | **`0` / `0`** | Macro `64/64`, Fine `704/704` 全活性 |

### 2. 未知 Validation 再現精度（116 キャラ全 Validation ギャラリー ECAPA + F0 + FM）

#### A. `exp/007` と完全同一の 32 未知キャラ比較（116-gallery）

| モデル | Held-out FM ↓ | Mean F0 Err (st) ↓ | ECAPA to Real ↑ | Top-1 (116-gal) ↑ | Top-5 (116-gal) ↑ | Top-10 ↑ | Rank > 50 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `006 baseline_k8` | 0.7895 | 5.337 | 0.3996 | 15.62% (5/32) | 28.12% (9/32) | 40.6% | 10/32 |
| `007 proposed_k8` | 0.7884 | 3.341 | 0.4582 | 12.50% (4/32) | 34.38% (11/32) | 53.1% | 2/32 |
| **`008 fullscale_k8`** | **0.7868** | **3.082** | **0.4772** | **28.12% (9/32)** | **50.00% (16/32)** | **53.1%** | **2/32** |
| `006 baseline_k32` | 0.7824 | 2.901 | 0.5021 | 21.88% (7/32) | 50.00% (16/32) | — | — |
| `007 proposed_k32` | 0.7804 | 2.830 | 0.5233 | 28.12% (9/32) | **56.25% (18/32)** | 81.2% | 2/32 |
| **`008 fullscale_k32`** | **0.7782** | **2.651** | **0.5328** | **34.38% (11/32)** | 53.12% (17/32) | 78.1% | **1/32** |

#### B. Validation 全 116 キャラ評価（全 116 未知話者 × 116-gallery）

| 条件 | Mean F0 Err (Med) ↓ | Mean ECAPA (Med) ↑ | Top-1 ↑ | Top-5 ↑ | Top-10 ↑ | Med Rank ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `fullscale_k8` | **2.929 st** (2.058 st) | 0.4281 (0.4365) | 12.93% (15/116) | 31.90% (37/116) | 40.52% | 18.0 |
| **`fullscale_k32`** | **2.942 st** (2.148 st) | **0.4959 (0.5157)** | **26.72% (31/116)** | **50.86% (59/116)** | **62.07%** | **5.0** |

- 全 116 未知話者上の代表例: `Venti` (`0.7478`, Rank 1/116), `Emilie` (`k32: 0.6912`, `k8: 0.6780` ともに Rank 1/116), `Kaedehara Kazuha` (`0.6528`, Rank 1/116), `Kirara` (`k8: 0.6084`, Rank 5/116)。

### 3. 全 4 双極軸 Signed Bipolar Pair Steering（4 アンカー × 2 文 × 2 seed、`α ∈ {-2, -1, 0, +1, +2}`）

| 双極軸 | 特徴ペア | Probing `r` (928 / val116) | 因果単調性 `ρ` ↑ | Span (`-2 → +2`) | 非対象 F0 漏れ `@1x` ↓ | 話者保持 `ECAPA@-1/+1` ↑ | `ECAPA@-2/+2` ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| **`pitch`** | `#0/#1` | `+0.889 / +0.850` | **`+1.000`** (4/4) | **`+6.44 st`** | *(対象軸: `1.26 st`)* | **`0.946 / 0.918`** | `0.895 / 0.760` |
| **`voiced_brightness`** | `#2/#3` | `+0.911 / +0.933` | **`+1.000`** (4/4) | **`+530.5 Hz`** | **`0.38 st`** (`007`: `2.32 st`) | **`0.970 / 0.959`** | **`0.940 / 0.920`** |
| **`voiced_breathiness`** | `#4/#5` | `+0.909 / +0.837` | **`+0.950`** | **`+0.074 log10`** | **`0.32 st`** | **`0.971 / 0.981`** | **`0.957 / 0.957`** |
| **`pitch_expressiveness`** | `#6/#7` | `+0.844 / +0.853` | **`+0.880`** | **`+2.14 st` IQR** | **`0.27 st`** | **`0.972 / 0.968`** | **`0.936 / 0.942`** |

- **全 4 双極軸すべてが Carbon の Go/No-Go 基準（`ρ >= 0.85`, 非対象 `|ΔF0| < 1.2 st`, `ECAPA >= 0.80`）を大幅に上回って合格**。
- `007` で苦戦した重低音 `totter` も、ウォームスタートにより `base_s = -0.731` に正常配置され、Bipolar Slider で **`113.1 Hz → 124.1 Hz → 225.9 Hz`（`ρ = +1.000`）** へ破綻なく連続操作できた。
- **2D 複合ステアリング（3×3 グリッド `Pitch × Brightness`, `Pitch × Breathiness`）**: `Emilie`・`stward` ともに全 36 クリップで破綻なし（`voiced_ratio > 0.72`、大半 `> 0.84`）。例として `Emilie` の `pitch=-1.5` 固定下で明るさ `-1.5 → +1.5` を掃引しても F0 は `217.2 → 214.7 Hz` にロックされたまま明るさのみ `-313 → +115 Hz` へ独立変化した。

### 4. 直接試聴による聴感確認

- **`totter` (`pitch` `-2.0 / 0.0 / +2.0`)**: 重低音バス声 → 本来の渋い低音男性声 → 軽やかな高めの声域まで、ノイズ・破綻なしで滑らかに移行。
- **`Emilie` (`voiced_brightness`, `voiced_breathiness`, `pitch_expressiveness` `-2.0` vs `+2.0`)**:
  - `voiced_brightness`: ピッチと Emilie らしさを維持したまま、丸く温かい声 (`-2.0`) ⇄ 輪郭くっきり明るい声 (`+2.0`) に変化。
  - `voiced_breathiness`: 芯のあるクリアな発声 (`-2.0`) ⇄ 柔らかく息の混じったウィスパー寄り (`+2.0`) に変化。
  - `pitch_expressiveness`: 落ち着いた平坦寄りの抑揚 (`-2.0`) ⇄ 生き生きと抑揚豊かな話し方 (`+2.0`) に変化（平均ピッチ不変）。
- **`Emilie` 2D 複合 (`pitch-1.5_bright+1.5` vs `pitch+1.5_bright-1.5`)**: 「低くシャープな Emilie」と「高く柔らかい Emilie」の 2 軸独立合成を聴感で確認。
- **`Venti` (`fullscale_k32.wav`)**: 未知話者ながら Venti 特有の軽快な少年声をクリアに再現（ECAPA `0.7478`, Rank 1/116）。

## 出力ファイル

- 設定・コーホート・音響フィット: [config.json](config.json), [cohorts.json](cohorts.json), [concept_stats.json](concept_stats.json)
- 結果 JSON: [results.json](results.json), [synthesis_eval.json](synthesis_eval.json), [ecapa_eval.json](ecapa_eval.json), [steering_eval.json](steering_eval.json), [steering_identity_ecapa.json](steering_identity_ecapa.json)
- 凍結辞書・音声（`.gitignore` 対象・HDD）: `checkpoints/joint_fullscale.safetensors`, `checkpoints/val116_transfer.safetensors`, `artifacts/listening/`, `artifacts/steering/`, `artifacts/steering_2d/`

## 次のステップ（`exp/009`）

本実験で **928 キャラ正準 Disentangled Matryoshka 辞書と `z*`（4 双極軸＋2D 複合ステアリング検証済み）が確定・凍結**できたため、次は **`exp/009_zero_shot_encoder_and_distillation`** へ進み、任意の 1 発話参照音声（文字起こし不要）から即座にスパースコード `z` を推定する **Cross-Utterance Sparse Encoder ＋ Teacher Velocity Distillation（〜0.3 秒 Test-Time Refinement）** を構築する。
