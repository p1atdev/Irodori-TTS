# 007_disentangled_matryoshka_steering

## 目的

[exp/006_matryoshka_e2e_sparse](../006_matryoshka_e2e_sparse/README.md) のレビューで見つかった 4 つの構造的課題（`coarse_k8` の F0 崩壊、Macro/Fine 部分空間の漏れ、正規化済みネイティブ条件空間のノルム不整合、および [exp/004](../004_feature_steering_benchmark/README.md) の `sc == 0.0` ステアリング評価バグ）を解消する **Disentangled Matryoshka E2E 疎辞書**（`DisentangledMatryoshkaBank`）を設計・実装し、同一データ・同一予算の厳密アブレーション（confound-free ablation）で検証した。

## 設計変更（Baseline `006` → Proposed `007`）

1. **ネイティブ条件空間の幾何に基づく平均アンカー `μ_0` + Soft RMS Calibration**
   - 凍結 Irodori-TTS-v4.1-Small のネイティブ `speaker_norm` トークンを実測したところ、`native_rms = 0.7127`、`mu0_rms = 0.6508`、`centered_rms = 0.2702` と、**エネルギーの 85.5% が全話者共通の直流平均 `μ_0`** に集中していることが判明。
   - ゼロ原点から `k=8` の少数特徴で `μ_0` を再構成させる無駄を廃し、凍結平均アンカー `μ_0` からの残差としてトークンを生成（`μ_0 + Δ`）。さらに `soft_rms_calibrate(target_rms=0.708, headroom=0.25)` により、ステアリングによる強めの編集時でもトークン RMS がネイティブ多様体から逸脱しないよう制御した（学習終了時 `coarse_rms = 0.807`、`full_rms = 0.931`）。
2. **Stop-Gradient 残差階層（`stopgrad_coarse=True`）＋ 部分空間直交化（`ortho_weight=0.1`）**
   - `full = soft_rms_calibrate(coarse.detach() + delta_fine)` により、細部辞書（Fine 448 原子）の勾配がマクロ辞書（Macro 64 原子）の粗い骨格を侵食しない残差階層を強制。
   - さらに Macro と Fine の辞書原子間のコサイン二乗ペナルティ（`orthogonality_loss`）を加え、部分空間の干渉を抑制。
3. **非負 Concept-Pair 弱教師付きスロット予約（`concept_weight=0.05`）**
   - Macro 64 原子の先頭 8 スロットを、音響指標から学習時に弱教師誘導する予約枠（`#0/#1: log_f0 up/down`、`#2/#3: F0直交化済み residual_centroid up/down`、`#4/#5: log_flatness up/down`、`#6/#7: f0_iqr_hz up/down`）として配置。残り 56 Macro + 448 Fine は完全に教師なしの表現力に充当。
   - `residual_centroid` は `160` 学習キャラ上で `spectral_centroid` を `log_f0` に線形回帰した残差（`slope=609.30, intercept=-2481.56`）であり、**ピッチと直交する声の明るさ・明瞭さ**を分離して学習させた。
4. **評価基盤の厳密化（バグ修正＋116キャラ全検証ギャラリー＋2文×2seed厳密加法ステアリング）**
   - [exp/lib/ecapa.py](../lib/ecapa.py): `dense` 未指定時に `ecapa_to_dense` が自己コサイン `1.0` にフォールバックするバグを修正し、`--extra-gallery-json` で **Validation 全 116 キャラギャラリーに対する Top-1 / Top-5 識別率** と、`--steering-json` で **ステアリング時の話者同一性保持（`ecapa_to_base`）** を計測可能にした。
   - [exp/lib/steering_eval.py](../lib/steering_eval.py): `exp/004` の `sc == 0.0` 不連続バグを排した厳密加法介入 `clamp_min(z_base + α · unit_strength, 0.0)`（`α ∈ {-1, 0, +1, +2, +3}`）を **2 テキスト × 2 シード = 4 生成平均** で評価。

## 実験条件（Confound-Free Ablation）

- **学習コーホート**: [exp/006](../006_matryoshka_e2e_sparse/cohorts.json) と完全同一の **160 キャラ**（F0 4帯域 × 40 キャラ）、完全同一の学習予算（**160 updates / 6400 steps**, `bf16`, `batch=4×2`）。
- **未知話者評価コーホート**: Validation split から F0 4帯域 × 8 キャラ = **32 未知キャラ**（[cohorts.json](cohorts.json)、`Cyrus`, `アストルフォ`, `agoat`, `totter`, `stward`, `Emilie`, `ガウェイン`, `ダビデ`, `Kirara`, `Kaedehara Kazuha` 等を含む）。各モデル 300 updates で凍結辞書上のスパースコード `z` のみ最適化。
- **ECAPA ギャラリー**: Validation split **全 116 キャラ**（`test` split 116 キャラは引き続き完全に未使用・封印）。
- **詳細設定**: [config.json](config.json) / 学習・転移コード: [run.py](run.py) / 評価・ステアリングコード: [eval_and_steer.py](eval_and_steer.py)。

## 結果

### 1. 未知 32 キャラ再現精度（116 キャラ全 Validation ギャラリー ECAPA + F0 + FM）

| 条件 | Held-out FM MSE ↓ | Mean F0 Err (st) ↓ | ECAPA to Real ↑ | Top-1 (116-gal) ↑ | Top-5 (116-gal) ↑ |
|---|---:|---:|---:|---:|---:|
| `baseline_k8` (`006`) | 0.7895 | 5.337 | 0.3996 | 15.62% (5/32) | 28.12% (9/32) |
| **`proposed_k8` (`007`)** | **0.7884** | **3.341 (-2.00 st)** | **0.4582 (+0.059)** | 12.50% (4/32) | **34.38% (11/32)** |
| `baseline_k32` (`006`) | 0.7824 | 2.901 | 0.5021 | 21.88% (7/32) | 50.00% (16/32) |
| **`proposed_k32` (`007`)** | **0.7804** | **2.830** | **0.5233 (+0.021)** | **28.12% (9/32)** | **56.25% (18/32)** |

- **部分空間直交性（`macro_fine_rms_cos`, 低いほど独立）**: `0.1087 → 0.0530`（**-51%**）。
- **死んだ特徴（Dead features）**: **0**（Macro `64/64`、Fine `448/448` 全活性）。
- **学習コーホート（160 キャラ）上のプロービング相関**:
  - `baseline`（教師なし）の Macro 最大相関は `|r| = 0.28–0.30` に分散。
  - `proposed` は予約スロットにクリーンに集約: `log_f0` (`#1: -0.838`, `#0: +0.717`), `residual_centroid` (`#2: +0.800`, `#3: -0.574`), `log_flatness` (`#5: -0.770`, `#4: +0.740`), `f0_iqr_hz` (`#6: +0.864`, `#7: -0.546`)。
- **代表的な個別キャラ（116 ギャラリー順位）**:
  - `Kirara` (`k8`): `baseline_k8` は F0 `140.0 Hz`（`17.66 st` 誤差、ECAPA `0.2085`, Rank 51/116）と低音男性声へ完全崩壊したのに対し、`proposed_k8` は F0 `347.1 Hz`（`1.94 st` 誤差、ECAPA `0.5521`, Rank 7/116）で明るく元気な高音女性声を維持。
  - `agoat` (`k32`): `baseline 0.5259 (Rank 9)` → **`proposed 0.6809 (Rank 1/116)`**。
  - `Cyrus` (`k32`): **`0.3900 (Rank 3/116)`**、`Kaedehara Kazuha`: **`0.6699 (Rank 1/116)`**、`鬼一法眼`: **`0.7194 (Rank 1/116)`**、`platnm`: **`0.7384 (Rank 1/116)`**、`ダビデ`: **`0.5550 (Rank 1/116)`**、`humus`: **`0.6108 (Rank 1/116)`**。

### 2. 厳密加法ステアリング評価（4 アンカー × 2 テキスト × 2 シード平均）

アンカー話者: `agoat` (高音女性), `Emilie` (中高音女性), `stward` (中低音男性), `totter` (低音男性)。

| システム | 軸 | 特徴 ID | 期待方向単調性 `ρ` ↑ | `Δ@+2x` (期待方向) | 副次漏れ `|ΔF0|` | 副次漏れ `|ΔResC|` | 話者保持 `ECAPA@+2x` ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline_matryoshka` | `f0_up` | `#4` | `-0.60` (失敗) | `-2.58 st` (逆行) | `2.58 st` | `168.3 Hz` | `0.7645` |
| `baseline_matryoshka` | `f0_down` | `#4` | `+0.60` | `+2.58 st` (`-2.58 st`) | `2.58 st` | `168.3 Hz` | `0.7645` |
| `baseline_matryoshka` | `res_bright_up` | `#63` | `+0.05` (失敗) | `-27.7 Hz` | `0.86 st` | `91.8 Hz` | `0.8049` |
| `baseline_matryoshka` | `res_bright_down` | `#1` | `-0.10` (失敗) | `-17.2 Hz` | `0.91 st` | `151.6 Hz` | `0.8886` |
| **`proposed_disentangled`** | **`f0_up`** | **`#0`** | **`+0.85`** | **`+1.26 st`** | `1.53 st` | **`99.0 Hz`** | **`0.8114`** |
| **`proposed_disentangled`** | **`f0_down`** | **`#1`** | **`+0.95`** | **`+4.45 st` (`-4.45 st`)** | `4.45 st` | **`90.2 Hz`** | `0.6566` |
| **`proposed_disentangled`** | **`res_bright_up`** | **`#2`** | **`+1.00`** (4/4) | **`+407.0 Hz`** | `2.32 st` | `407.0 Hz` | **`0.7995`** |
| **`proposed_disentangled`** | **`res_bright_down`** | **`#3`** | **`+1.00`** (4/4) | **`+165.1 Hz` (`-165.1 Hz`)** | **`0.89 st`** | `165.1 Hz` | **`0.9218`** |

- バグ修正後の厳密加法評価では、`baseline_matryoshka` (`006`) は **4 軸中 3 軸が因果破綻**（`f0_up` は Macro 上位に正相関特徴が存在せず逆方向、`res_bright_up/down` は `ρ ≈ 0`）。
- **`proposed_disentangled` (`007`) は 4 軸すべてで高い単調性・期待方向シフトを達成**。特に F0 直交化済み明るさ軸 `#2 / #3` は全 4 アンカーで **`ρ = +1.00`** を記録し、`res_bright_down` (`#3`) は **`|ΔF0| = 0.89 st`、`ECAPA@+2x = 0.9218`** と極めて高い話者同一性・直交性を実現した。

### 3. 直接試聴による聴感確認

- **`Kirara` (`k8` 比較)**:
  - `baseline_k8.wav`: 完全に重低音の男性声へ崩壊。
  - `proposed_k8.wav`: Kirara 本来の明るく元気な高音女性声をクリアに再現。
- **`Emilie` (`proposed_disentangled` ステアリング)**:
  - `f0_down` (`#1`, `α = 0.0 → +2.0`): 柔らかい高めの女性声から、破綻やノイズなしにクールで落ち着いた低めアルト／メゾソプラノへ滑らかに変化。
  - `res_bright_up` (`#2`, `α = +2.0`): Emilie の話者性を維持したまま、輪郭がくっきり明るい声質へ変化。
  - `res_bright_down` (`#3`, `α = +2.0`): ピッチも Emilie らしさもほぼ維持したまま、角が取れて柔らかく温かみのある声質へ変化。
- **`stward` (`proposed_disentangled` ステアリング)**:
  - `f0_up` (`#0`, `α = 0.0 → +2.0`): 落ち着いた青年男性声から、不自然さや破綻なく自然により高く軽やかな声域へシフト。

## 出力ファイル

- 設定・コーホート: [config.json](config.json), [cohorts.json](cohorts.json), [concept_stats.json](concept_stats.json)
- 結果 JSON: [results.json](results.json), [synthesis_eval.json](synthesis_eval.json), [ecapa_eval.json](ecapa_eval.json), [steering_eval.json](steering_eval.json), [steering_identity_ecapa.json](steering_identity_ecapa.json)
- 音声・重み（`.gitignore` 対象・HDD）: `artifacts/listening/`, `artifacts/steering/`, `checkpoints/`

## 次のステップ（`exp/008` への提言）

1. **全学習話者（928 キャラ）へのスケールアップ**: `DisentangledMatryoshkaBank` を F0 帯域逆頻度重み付きサンプリングで全 928 学習キャラへ拡張し、全 116 Validation キャラで評価する（`test` 116 キャラは最終確認まで封印）。
2. **1 クリップ・文字起こし不要の高速話者符号化（Teacher Velocity Distillation + Cross-Utterance Sparse Encoder）**: 学習済み `DisentangledMatryoshkaBank` 上で、任意の 1 発話参照音声から数秒で高精度スパースコード `z` を推論できるエンコーダ＋テスト時精錬パイプラインを構築する。
