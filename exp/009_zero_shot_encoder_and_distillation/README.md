# 009_zero_shot_encoder_and_distillation

## 目的

[exp/008_fullscale_disentangled_dictionary](../008_fullscale_disentangled_dictionary/README.md) で確定・凍結した 928 キャラ正準 Disentangled Matryoshka 辞書（`64 Macro + 704 Fine = 768`, `code_dim=256`, `k=8+24`）の上に、**任意の 1 発話参照音声のみ（文字起こし不要・完全オフライン）** から編集可能なスパースコード `z` を即時推論する **Zero-Shot Encoder（`PaletteZeroShotEncoder`）＋ 高速 Probe-TVD Test-Time Refinement（`ProbeTVDRefiner`）** を実装・検証した。

## 構成

- **NVMe SSD リファレンスキャッシュ（[build_cache.py](build_cache.py)）**:
  - 928 学習キャラ（`27,121` クリップ、`2,155.8 MiB`）＋ 116 Validation キャラ（`3,502` クリップ、`272.1 MiB`）の `train` 発話から `S_ref = encode_reference(teacher, latent)`（`bf16` CSR パック）と有声限定 5D DSP `a_ref` を `/home/plat/.cache/irodori-palette/exp009_ref_cache/` に事前抽出（`test` 116 キャラは完全封印）。
- **`PaletteZeroShotEncoder`（[exp/lib/zero_shot.py](../lib/zero_shot.py)、3.54M パラメータ）**:
  - 2 層 `PerceiverBlock(dim=384, heads=6)` → `256D` ボトルネック（`p=256 < n=928` で過適合防止）→ 凍結辞書結合ヘッド（`h_macro @ D_macro.T`, `h_fine @ D_fine.T`）＋ `exp/008` と完全同一の `topk_ste` / Pole Winner Gating / `soft_rms_calibrate`。ECAPA-TDNN は入力から除外し独立評価ジャッジを維持。
- **2 ステージ学習（[train.py](train.py)）**:
  - **Stage 1（55 秒, 3,000 steps, batch 64×2）**: 凍結 `008` 教師コード `z*`・トークン再構成・活性/非活性 50/50 バランス損失・双極概念整合・異発話間 `h_fine` 一貫性・RMS テザー。
  - **Stage 2（26.9 分, 4,000 steps, batch 16）**: Cross-Utterance Teacher Velocity & Duration Distillation（クリップ `A` 推定トークンで、別発話 `B ≠ A` 上の凍結 Teacher 決定的速度場 `v_teach(..., S_ref^A)` に蒸留）。Best step 1,500（`val116_tvd_nmse = 0.02320`）。
- **文字起こし不要 1-Clip Probe-TVD TTR（`ProbeTVDRefiner`, 20 steps）**:
  - 固定短文プローブ 2 本上で `S_ref` 条件 4-step Euler ロールアウト → 層化 4 時刻の教師速度場 $V_{\text{target}}$ を 1 回キャッシュ → 12 step STE Support 適応 ＋ 8 step Support 固定 Exact Polish（実測 **`824 ms`/話者**）。

## 結果

### 1. 1-Clip 再現精度（Validation 全 116 キャラ & 同一 32 キャラ比較、116 キャラ全ギャラリー）

| 方式（1-Clip 文字起こし不要 vs 上限基準） | 推論時間 | All 116 ECAPA (Med) ↑ | All 116 Top-1 / Top-5 ↑ | All 116 Ref-F0 Err (Med) ↓ | Val32 ECAPA ↑ | Val32 Top-1 / Top-5 ↑ | Non-eroge58 ECAPA ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `native_1clip`（編集不可・公式上限） | ~5 ms | `0.5141` (`0.5244`) | `33.6%` / `54.3%` | `2.147 st` (`1.489`) | `0.5693` | `50.0%` / `65.6%` | `0.5561` |
| `008 oracle_multiclip_k32`（多発話+テキスト上限） | ~20 min | `0.4959` (`0.5157`) | `26.7%` / `50.9%` | `2.942 st`* (`2.148`*) | `0.5328` | `34.4%` / `53.1%` | `0.5385` |
| `zs_1clip_k8`（即時 Zero-Shot Macro） | **9.2 ms** | `0.4090` (`0.4212`) | `6.9%` / `24.1%` | `3.247 st` (`2.495`) | `0.4284` | `6.2%` / `37.5%` | `0.4436` |
| **`zs_1clip_k32`（即時 Zero-Shot）** | **9.2 ms** | **`0.4339`** (`0.4447`) | `10.3%` / `32.8%` | `3.137 st` (`2.172`) | **`0.4884`** | **`25.0%` / `53.1%`** | **`0.4854`** |
| **`zs_ttr20_1clip_k32`（+ 20-step Probe-TVD）** | **824 ms** | **`0.4418`** (`0.4567`) | **`15.5%` / `35.3%`** | **`2.794 st` (`1.995`)** | `0.4805` | `21.9%` / `46.9%` | `0.4680` |

*\*`008` はカタログ F0 基準。*

- **即時 Zero-Shot（`9.2 ms`）の飛躍**:
  - `exp/005` Ridge（`0.2558`）から **`+0.178` 改善（`0.4339`）** し、Carbon の Zero-Shot 合格基準 `>= 0.430`・中央値 Ref-F0 誤差 `<= 2.2 st`（`2.172 st`）・反対極同時活性 `0/116` をクリア。
  - `val32` サブセットでは **わずか 9.2 ms の 1 クリップ推論で Top-5 `53.12% (17/32)`・Median Rank `4.5`** と `exp/008` の多発話 240-round オラクルと並ぶ水準に到達。
  - `val32` 異発話間の一貫性（clip 0, 1, 2）: `tokens_full` コサイン **`0.8262`**、`z_fine` コサイン `0.5341`。
- **Probe-TVD TTR20（`824 ms`）の効果と課題**:
  - `all116` 全体では ECAPA `0.4339 → 0.4418`、Top-1 `10.3% → 15.5% (12 → 18/116)`、F0 誤差 `3.137 → 2.794 st`（中央値 `1.995 st`）、1-Clip 双極 Probing 相関も `0.77/0.23/0.47/0.40 → 0.83/0.64/0.72/0.61` と大幅改善。個別でも `Venti`（`0.522 → 0.658`, Rank 1/116）、`Paimon`（`0.505 → 0.614`, Rank 2/116、`native_1clip 0.520` 超え）、`Kirara`（`0.144 → 0.525`, Rank 74 → 8）などで劇的に改善。
  - 一方、Carbon の TTR 目標（`all116 >= 0.470`, `val32 >= 0.500`）には届かず、`val32` / 非 `eroge_v2` 平均では微減（`0.488 → 0.481`）。主因として **(a)** `zs_1clip` の `fine_l1` が `008` オラクルより 33% 縮小（`5.72 vs 8.56`）、**(b)** Probe-TVD の 4-step ロールアウトが `cfg=1.0`（ガイダンスなし）だったため合成プローブ軌道 $\hat{x}_0$ がやや曖昧だった可能性が挙げられる。

### 2. 1-Clip 推定コードからの直接 4 軸双極ステアリング & 2D 複合ステアリング

| 起点システム | 双極軸 | 因果単調性 `ρ` ↑ | Span (`-2 → +2`) | 非対象 F0 漏れ `@1x` ↓ | 話者保持 `ECAPA@-1/+1` ↑ | `ECAPA@-2/+2` ↑ |
|---|---|---:|---:|---:|---:|---:|
| `zs_1clip` (`9.2ms`) | **`pitch`** (`#0/#1`) | **`+0.975`** | `+3.62 st` | *(対象: `0.81 st`)* | `0.956 / 0.946` | `0.915 / 0.886` |
| `zs_1clip` (`9.2ms`) | **`voiced_brightness`** (`#2/#3`) | **`+0.975`** | **`+561.8 Hz`** | **`0.26 st`** | `0.970 / 0.970` | `0.955 / 0.946` |
| `zs_1clip` (`9.2ms`) | `voiced_breathiness` (`#4/#5`) | `-0.050` *(要改善)* | `+0.009 log10` | `0.25 st` | `0.985 / 0.983` | `0.975 / 0.966` |
| `zs_1clip` (`9.2ms`) | **`pitch_expressiveness`** (`#6/#7`) | **`+0.950`** | `+0.62 st` | **`0.46 st`** | `0.966 / 0.963` | `0.944 / 0.942` |
| `zs_ttr20_1clip` | **`pitch`** (`#0/#1`) | **`+1.000`** | **`+7.53 st`** | *(対象: `1.57 st`)* | `0.922 / 0.911` | `0.851 / 0.715` |
| `zs_ttr20_1clip` | **`voiced_brightness`** (`#2/#3`) | **`+1.000`** | **`+673.6 Hz`** | **`0.38 st`** | `0.940 / 0.944` | `0.908 / 0.904` |
| `zs_ttr20_1clip` | `voiced_breathiness` (`#4/#5`) | `+0.150` *(要改善)* | `+0.004 log10` | `0.23 st` | `0.954 / 0.972` | `0.917 / 0.943` |
| `zs_ttr20_1clip` | **`pitch_expressiveness`** (`#6/#7`) | `+0.800` | `+1.34 st` | **`0.31 st`** | `0.939 / 0.941` | `0.913 / 0.898` |

- **1-Clip 推定コード上の 2D `Pitch × Brightness`（2 文 × 2 seed, 対数幾何平均 F0）**:
  - `Emilie`（全 9 セル `voiced_ratio 0.87–0.88`）: `pitch=-1.5` (`233–240 Hz`, 明るさ `-460 → -139 Hz`)、`pitch=0.0` (`249–250 Hz`, `-406 → -148 Hz`)、`pitch=+1.5` (`291–303 Hz`, `-325 → -64 Hz`) と **全行・全列で完全単調かつ 2 軸独立**。
  - `stward`（全 9 セル `voiced_ratio 0.87–0.89`）: `pitch=-1.5` (`147–155 Hz`, `131 → 606 Hz`)、`pitch=0.0` (`163–174 Hz`, `116 → 603 Hz`)、`pitch=+1.5` (`228–242 Hz`, `42 → 603 Hz`) と同様に完全直交。
- **`voiced_breathiness` の 1-Clip 時低下の観察**: `Emilie` 単体では `zs_1clip`/`zs_ttr20` とも `ρ = +0.90` を維持した一方、`agoat`/`stward`/`totter` で `base_s` のズレ・縮小 Fine コードとの干渉により効果が相殺された。

### 3. 直接試聴による確認

- **`Venti` (`native_1clip` → `zs_1clip_k32` → `zs_ttr20_1clip_k32`)**: `zs_1clip_k32`（`9.2 ms`）でやや低め・柔らかかった声が、`zs_ttr20_1clip_k32`（`0.8 s`）で `native_1clip` とほぼ区別がつかない Venti 特有の軽やかで透明な少年声へ収束。
- **`Paimon` (`zs_ttr20_1clip_k32`)**: 1 クリップ・文字起こしゼロから Paimon 本人の高音・張りのある声質を破綻なく再現（ECAPA `0.6138`, Rank 2/116）。
- **`Emilie` 1-Clip 2D (`pitch-1.5_bright+1.5` vs `pitch+1.5_bright-1.5`)**: 1 クリップ推定から直接「低くシャープな Emilie」と「高く柔らかい Emilie」を綺麗に描き分け。
- **`stward` 1-Clip `pitch` (`-2.0` vs `+2.0`)**: 落ち着いた低音青年声から明るく高めの声域まで破綻なくシフト。

## 出力ファイル

- 設定・学習/評価結果: [config.json](config.json), [train_results.json](train_results.json), [eval_summary.json](eval_summary.json), [synthesis_eval.json](synthesis_eval.json), [ecapa_eval.json](ecapa_eval.json), [steering_eval.json](steering_eval.json), [steering_identity_ecapa.json](steering_identity_ecapa.json)
- スクリプト: [build_cache.py](build_cache.py), [train.py](train.py), [eval_and_steer.py](eval_and_steer.py)
- 重み・音声（`.gitignore` 対象・HDD）: `checkpoints/zs_encoder_{stage1,best}.safetensors`, `checkpoints/val116_inferred_1clip.safetensors`, `artifacts/`
- SSD キャッシュ: `/home/plat/.cache/irodori-palette/exp009_ref_cache/`

## 残課題と次の手（`exp/010` または `009b` 改善候補）

1. **Probe-TVD TTR の `cfg=3.0` ロールアウト化 ＋ Fine 縮小（`fine_l1: 5.72 → 8.56`）解消**: 4-step ロールアウトに CFG を入れて明瞭な音声多様体プローブを作り、Stage 2 の学習でも `z_fine` 縮小を防ぐコサイン＋L1 ノルム整合を入れることで、`zs_ttr20` を `all116 >= 0.470` / `val32 >= 0.51+`（`native_1clip` に肉薄）へ押し上げる。
2. **1-Clip 時 `voiced_breathiness` の安定化**: 1-Clip DSP 側の `a_ref` 過大バイアス（`ac_shortcut` の重み過大による `base_s ≈ ±0.55` 張り付き）と `bipolar` 損失バランスを調整し、`#4/#5` も 1-Clip から全アンカー単調化する。
3. 上記が Validation 116 で全 Go/No-Go を通過した時点で、封印中の **`sae_split="test"`（116 キャラ）** を最終評価として開封する。
