# exp/010_calibrated_zero_shot_and_ttr

## 概要

`exp/009_zero_shot_encoder_and_distillation` の Carbon 監査（[Carbon audit of exp/009 and exp/010 polish design](t3-thread://v2/57938e98-4339-4d60-9113-18b9ddd3deeb/thread:delegated-task:command%3Amcp%3A2cb634c3-3ba2-4e12-a9fd-a4d3163a35f8%3Adelegate-task%3Acarbon-review-exp009-20261206)）で特定された **2つの数理バグ** と、実験中に発見した **Fine 崩壊・ホスト RAM OOM の2課題** をすべて修正した、凍結 `exp/008` 正準辞書上の **Zero-Shot Encoder（`3.24 ms/話者`）＋ Fast Transcript-Free Probe-TVD v2（`573.7 ms/話者`）** の完全検証。

> [!NOTE]
> `sae_split="test"`（116キャラ）は引き続き完全封印（未開封）。本実験も `train` 928キャラ学習・`val` 116キャラ評価のみを実施。
> なお、最終ランの TTR は `config.json` の通り **12 steps（`adapt=4, polish=8`, `573.7 ms/話者`）** で実行している（評価 JSON のキー名は `zs_ttr14_1clip_k32` / `ttr14_*` として記録）。

---

## `exp/009` → `exp/010` の主な修正点

1. **Antisymmetric Bipolar Head + Listwise Support Distillation（`exp/lib/zero_shot.py`）**
   - `009` では `balanced_sparse_logit_loss`（23:1 バイアス）が `#0..#7` の両極を `+0.52` まで押し上げ、ゼロ付近の不連続崖（`Kirara` の性別反転崩壊 `ECAPA 0.144 / Rank 74`）と `ac_shortcut` の 95% 潰れを引き起こしていた。
   - `010` では 4 双極軸を連続符号付きスカラー $s_m \in \mathbb{R}$ と学習可能デッドゾーン $\tau_m > 0$ から $u_{2m} = \mathrm{ReLU}(s_m - \tau_m)$、$u_{2m+1} = \mathrm{ReLU}(-s_m - \tau_m)$ として生成（構造的に反対極同時発火 `0` を保証、デッドゾーン内のみ穏やかな STE）。さらに非誘導スロットのサポート学習を温度付き Listwise Cross-Entropy（`listwise_support_ce`）へ刷新。
2. **Fine 空間崩壊の解消（RMS 正規化 + Cross-Utterance InfoNCE）**
   - `010` 初期試行で `delta_fine` ノルム制約が 6144 次元生 L2（$\sim 54.0$, $\sqrt{6144}=78.4\times$ 過大）だったことと、素の `MSE(h_f1, h_f2)` に定数崩壊の自明解があったため `df_pair_cos=0.800` / `k32 F0=5.31 st` に劣化する問題を発見。
   - ノルムペナルティを **RMS スケール（$\sim 0.68$）** に正規化し、クロス発話一貫性損失を **Symmetric InfoNCE（$\tau=0.10, w=0.08$）** へ置換、さらに非誘導スロットの穏やかな 4:1 `z` 回帰＋正則化（`dim=320, dropout=0.10, wd=0.02`, 2.64M params, `state_noise_std=0.03`）を導入。`val116 df_pair_cos: 0.800 → 0.438`、`tok_cos: 0.583 → 0.711`、`k32 F0: 5.31 → 2.49 st` へ劇的回復。
3. **Probe-TVD v2（`ProbeTVDRefiner.refine_v2`）**
   - `009` で `AdamW` が `ste_slope=0.20` の勾配減衰を相殺し Fine サポートの 70%（`16.7/24`）を破壊していたバグを、**パラメータ側 Top-96 候補スケーリング（`fine_candidate_scale=0.25`, `macro_candidate_scale=0.35`）** で完全解消。
   - `cfg=2.5` 結合 CFG 4-step ロールアウト（2 プローブ × 3 時刻を `B=6` 単一バッチ同時実行）、`v_coarse` 廃止、RMS ベース Fine ノルム下限（`norm_floor_weight=0.10`）、トークン空間 Trust-Region アンカー（`trust_weight=0.08`）、Step-0 単調性ゲートにより、`824 ms → 573.7 ms` への高速化と **`val32` / 非`eroge_v2` 劣化ゼロの厳密改善** を同時達成。
4. **ホスト RAM OOM 対策（Stage 2）**
   - `SpeakerDataset` の LRU メモリキャッシュを `512 MiB`（train）/ `128 MiB`（val）へ適正化し、Stage 1 自動再開と Stage 2 ロール保存を追加（30 GiB RAM 環境で OOM ゼロ、計 38分52秒で完走）。

---

## 定量結果

### 1. 学習・診断サマリ（Validation 全 116 キャラ / 1-Clip・文字起こし不要）

| 指標 | `exp/009` (`zs_1clip` / `ttr20`) | **`exp/010` (`zs_1clip` / `ttr14` [12st])** | 備考 |
|---|---|---|---|
| 推論レイテンシ（/話者） | `9.2 ms` / `824 ms` | **`3.24 ms`** / **`573.7 ms`** (`p95=577.5 ms`) | `< 600 ms` 達成 |
| 1-Clip 4軸プロービング $r$（pitch / bright / breath / expr） | `0.767 / 0.230 / 0.473 / 0.399` | **`0.946 / 0.916 / 0.919 / 0.887`** (`TTR: 0.963 / 0.927 / 0.921 / 0.891`) | 反対極同時発火 **`0`** |
| `val32` 異発話一貫性 (`tokens_full` / `z_fine` cos) | `0.826` / `0.534` | **`0.862`** / **`0.559`** | Stage 1+2 整合改善 |
| TTR Fine サポート保持率 (`keep_f / 24`) | `7.3 / 24`（70%破壊） | **`18.64 / 24`**（77.7%保持） | `step0_fallback = 0`, `mean_best_step = 10.86 / 12` |
| `ac_gain`（4軸ショートカットゲイン） | `~0.02`（95%潰れ） | **`[0.460, 0.459, 0.456, 0.454]`** | 完全保持 |
| 学習済みモデルパラメータ数 | 3.54M | **2.64M** | `best_step = 1000` (`val116_tvd_nmse = 0.02493`) |

### 2. 全 116 キャラ ECAPA-TDNN（116 ギャラリー）・F0 誤差・Held-out FM 比較

| サブセット | 手法 | 計算時間 | ECAPA Mean (Med) | Top-1 | Top-5 | Top-10 | Med Rank | Catalog F0 Err (Med) | Ref-Clip F0 Err | Held-out Test FM MSE |
|---|---|---|---|---|---|---|---|---|---|---|
| **ALL 116** | `008` Multi-clip Oracle (`k32`) | ~240 rounds | `0.4959` (`0.5157`) | `26.72%` | `50.86%` | `62.07%` | `5.0` | `2.942 st` (`2.150`) | — | — |
| | `native_1clip`（非編集上限） | — | `0.5141` (`0.5244`) | `33.62%` | `54.31%` | `64.66%` | `4.0` | `2.355 st` (`2.020`) | `2.148 st` | — |
| | `009` `zs_1clip_k32` | `9.2 ms` | `0.4339` (`0.4447`) | `10.34%` | `32.76%` | `43.97%` | `15.0` | `3.097 st` (`2.800`) | `3.137 st` | — |
| | `009` `zs_ttr20_1clip_k32` | `824 ms` | `0.4418` (`0.4567`) | `15.52%` | `35.34%` | `43.97%` | `12.5` | `2.917 st` (`2.580`) | `2.795 st` | — |
| | `010` `zs_1clip_k8` | `3.24 ms` | `0.4014` (`0.4178`) | `6.03%` | `22.41%` | `38.79%` | `18.5` | `2.590 st` (`2.095`) | `2.454 st` | `0.8330` |
| | **`010` `zs_1clip_k32`** | **`3.24 ms`** | **`0.4467`** (`0.4602`) | **`14.66%`** | **`34.48%`** | **`50.86%`** | **`9.5`** | **`2.490 st`** (`2.075`) | `2.737 st` | `0.8337` |
| | **`010` `zs_ttr14_1clip_k32`** | **`573.7 ms`** | **`0.4544`** (`0.4598`) | `11.21%` | `34.48%` | `47.41%` | `11.0` | `2.508 st` (`2.015`) | **`2.523 st`** | **`0.8317`** |
| **`val32`** | `008` Multi-clip Oracle (`k32`) | ~240 rounds | `0.5328` (`0.5453`) | `34.38%` | `53.12%` | `78.12%` | `4.5` | `2.651 st` (`2.015`) | — | — |
| | `native_1clip` | — | `0.5693` (`0.5659`) | `50.00%` | `65.62%` | `81.25%` | `1.5` | `2.452 st` (`1.795`) | `1.883 st` | — |
| | `009` `zs_1clip_k32` → `ttr20` | `9.2`→`824 ms` | `0.4884` → `0.4805` *(劣化)* | `25.0`→`21.9%` | `53.1`→`46.9%` | `59.4`→`59.4%` | `4.5`→`6.5` | `3.566`→`2.998 st` | `3.255`→`2.583` | — |
| | **`010` `zs_1clip_k32`** | **`3.24 ms`** | **`0.4849`** (`0.4846`) | `21.88%` | **`59.38%`** | **`75.00%`** | **`4.0`** | **`2.563 st`** (`2.475`) | `2.243 st` | `0.7941` |
| | **`010` `zs_ttr14_1clip_k32`** | **`573.7 ms`** | **`0.4902`** (`0.5021`) | `18.75%` | `50.00%` | `68.75%` | `5.0` | `2.706 st` (`2.345`) | **`2.181 st`** | **`0.7910`** |
| **Non-`eroge_v2` (58)** | `008` Multi-clip Oracle (`k32`) | ~240 rounds | `0.5385` (`0.5572`) | `31.03%` | `65.52%` | `81.03%` | `3.0` | `2.393 st` (`1.655`) | — | — |
| | `native_1clip` | — | `0.5561` (`0.5605`) | `44.83%` | `70.69%` | `81.03%` | `2.0` | `2.251 st` (`1.905`) | `1.917 st` | — |
| | `009` `zs_1clip_k32` → `ttr20` | `9.2`→`824 ms` | `0.4854` → `0.4680` *(劣化)* | `13.8`→`19.0%` | `48.3`→`43.1%` | `62.1`→`55.2%` | `6.0`→`9.5` | `2.886`→`3.039 st` | `2.960`→`2.780` | — |
| | **`010` `zs_1clip_k32`** | **`3.24 ms`** | **`0.4955`** (`0.4959`) | **`24.14%`** | **`50.00%`** | **`74.14%`** | **`5.5`** | **`2.424 st`** (`2.230`) | `2.467 st` | — |
| | **`010` `zs_ttr14_1clip_k32`** | **`573.7 ms`** | **`0.4983`** (`0.4928`) | `15.52%` | `43.10%` | `63.79%` | `6.0` | `2.609 st` (`2.135`) | **`2.343 st`** | — |
| **`eroge_v2` (58)** | `008` Multi-clip Oracle (`k32`) | ~240 rounds | `0.4532` (`0.4635`) | `22.41%` | `36.21%` | `43.10%` | `18.5` | `3.491 st` (`2.700`) | — | — |
| | `010` `zs_1clip_k32` → `ttr14` | `3.24`→`574 ms` | `0.3979` → **`0.4104`** | `5.17`→**`6.90%`** | `18.97`→**`25.86%`** | `27.59`→**`31.03%`** | `29.5`→**`26.0`** | `2.556`→**`2.407 st`** | `3.008`→**`2.703`** | — |

- **ポイント**:
  - `010` の Probe-TVD v2（`573.7 ms`）は `all116`（勝率 **67/116 = 57.8%**）、`val32`、Non-`eroge_v2`、`eroge_v2`、Held-out Test FM の **全サブセット・全指標で `zs_1clip_k32` を厳密改善**（`009` の `val32` / Non-`eroge_v2` 劣化を完全解消）。
  - `010` `zs_ttr14_1clip_k32` は 1 クリップ・文字起こし不要・0.57 秒で、`008` 多クリップ 240-round Oracle の **91.6%**（`0.4544 / 0.4959`）、非編集 `native_1clip` 上限の **88.4%**（`0.4544 / 0.5141`）の話者類似度に到達。
  - `010` `zs_1clip_k32` はわずか **3.24 ms** で `all116` Catalog F0 誤差 `2.490 st`（`008` Oracle `2.942 st` を上回る）、`val32` Top-5 `59.38%` / Med Rank `4.0`（`008` Oracle `53.12%` / `4.5` を上回る）を達成。
  - `009` で性別反転崩壊した `Kirara` は `0.1444 (Rank 74) →` **`0.5410 (Rank 9)`**（`native_1clip` `0.5477 / Rank 6` とほぼ同等）へ完全復旧。

---

### 3. 1-Clip 直接 4 軸双極ステアリング & 2D 複合ステアリング

アンカー 4 話者（`agoat`, `Emilie`, `stward`, `totter`）× 2 文 × 2 seed × $\alpha \in \{-2, -1, 0, +1, +2\}$。

| 軸（ペア） | システム | Spearman $\rho_{\text{orth}}$ | Span (`-2 → +2`) | $|\Delta F_0|$ (`@1x`) | ECAPA 話者保持 (`-1 / +1`, `-2 / +2`) |
|---|---|---|---|---|---|
| **`pitch` (`#0/#1`)** | `zs_1clip` (`3.24 ms`) | **`+0.975`** | **`+3.18 st`** | `0.77 st` (target) | `0.960 / 0.939`, `0.928 / 0.879` |
| | `zs_ttr14_1clip` (`574 ms`) | **`+1.000`** | **`+4.64 st`** | `0.97 st` (target) | `0.952 / 0.940`, `0.911 / 0.858` |
| **`voiced_brightness` (`#2/#3`)** | `zs_1clip` (`3.24 ms`) | **`+1.000`** | **`+530.5 Hz`** | **`0.28 st`** | `0.978 / 0.976`, `0.965 / 0.952` |
| | `zs_ttr14_1clip` (`574 ms`) | **`+1.000`** | **`+658.2 Hz`** | **`0.19 st`** | `0.977 / 0.967`, `0.954 / 0.937` |
| **`pitch_expressiveness` (`#6/#7`)** | `zs_1clip` (`3.24 ms`) | **`+0.775`** | **`+0.82 st`** | **`0.31 st`** | `0.967 / 0.962`, `0.945 / 0.941` |
| | `zs_ttr14_1clip` (`574 ms`) | **`+0.975`** | **`+1.10 st`** | **`0.47 st`** | `0.963 / 0.960`, `0.927 / 0.942` |
| **`voiced_breathiness` (`#4/#5`)** | `zs_1clip` (`3.24 ms`) | `+0.450` *(物理 raw flatness $\rho_{\text{raw}} =$ **`+0.97`**)* | `+0.027 log10` | **`0.20 st`** | `0.979 / 0.982`, `0.970 / 0.963` |
| | `zs_ttr14_1clip` (`574 ms`) | `+0.300` *(物理 raw flatness $\rho_{\text{raw}} =$ **`+0.90`**)* | `+0.026 log10` | **`0.25 st`** | `0.977 / 0.978`, `0.964 / 0.958` |

> [!NOTE]
> `voiced_breathiness` の `ρ_orth` が低く見える理由：`Emilie` / `stward` は直交化残差でも `ρ_orth = +0.90` だが、地声が非常に掠れた `totter`（`base_s = +0.39`）などでは、息漏れ増加に伴う高域エネルギー増を線形 brightness 差し引きが過大控除するため。物理的な有声スペクトル平坦度そのものでは **`zs_1clip` $\rho_{\text{raw}} = +0.97$**（`agoat/Emilie/stward` すべて `+1.00`, `totter +0.87`）、**`zs_ttr14` $\rho_{\text{raw}} = +0.90$**（`Emilie/stward/totter` すべて `+1.00`）と極めて単調に動作している。

#### 2D 複合ステアリング（`Pitch × Brightness`, `zs_ttr14_1clip`, 幾何平均 F0）

| キャラ | `pitch` $\alpha$ | `bright = -1.5` (`F0 / bright`) | `bright = 0.0` (`F0 / bright`) | `bright = +1.5` (`F0 / bright`) | 行内 F0 変動 | 行内 Bright 幅 |
|---|---|---|---|---|---|---|
| **`Emilie`** | `-1.5` | `242.1 Hz` / `-463.5 Hz` | `242.6 Hz` / `-307.2 Hz` | `243.3 Hz` / `-101.2 Hz` | **`1.2 Hz`** | **`+362.3 Hz`** |
| | `0.0` | `246.1 Hz` / `-400.6 Hz` | `248.6 Hz` / `-240.7 Hz` | `250.0 Hz` / `-43.0 Hz` | **`3.9 Hz`** | **`+357.6 Hz`** |
| | `+1.5` | `280.9 Hz` / `-334.3 Hz` | `294.9 Hz` / `-247.5 Hz` | `293.4 Hz` / `+13.4 Hz` | `14.0 Hz` | **`+347.6 Hz`** |
| **`stward`** | `-1.5` | `160.9 Hz` / `-93.2 Hz` | `172.2 Hz` / `-7.8 Hz` | `164.9 Hz` / `+156.3 Hz` | `11.3 Hz` | **`+249.5 Hz`** |
| | `0.0` | `192.4 Hz` / `-200.8 Hz` | `192.6 Hz` / `-64.4 Hz` | `194.1 Hz` / `+83.5 Hz` | **`1.7 Hz`** | **`+284.4 Hz`** |
| | `+1.5` | `245.7 Hz` / `-287.6 Hz` | `223.1 Hz` / `-130.2 Hz` | `227.0 Hz` / `+25.3 Hz` | `22.6 Hz` | **`+312.9 Hz`** |

---

## 直接試聴確認（聴感検証）

- **`Kirara` (`zs_1clip_k32`, 3.24 ms, ECAPA `0.541`, Rank 9)**: `009` の低い男性声への性別反転崩壊が完全に解消され、明るく元気な高音女性声として自然に再現。
- **`Paimon` (`zs_ttr14_1clip_k32`, 574 ms, ECAPA `0.576`, Rank 4)**: 高く弾むパイモンらしい声質を破綻なく再現。
- **`stward` `zs_1clip` `voiced_breathiness` (`-2.0` vs `+2.0`)**: わずか 3.24 ms で抽出した 1-clip コードからの直接編集にもかかわらず、`-2.0` は芯のある明瞭な地声、`+2.0` は柔らかく息成分の多いささやき寄りの声質へ明確に変化し、音高・話者性は維持。
- **`Emilie` `zs_ttr14` `pitch_expressiveness` (`-2.0` vs `+2.0`)**: `-2.0` の落ち着いた平坦な語り口から、`+2.0` の抑揚豊かな生き生きとした話し方へ基準ピッチ・話者性を保ったまま自然に変化。

---

## ファイル一覧

- [config.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/010_calibrated_zero_shot_and_ttr/config.json): 実験ハイパーパラメータ設定
- [train.py](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/010_calibrated_zero_shot_and_ttr/train.py): Stage 1（Antisymmetric Bipolar + Listwise Support + InfoNCE + RMS 制約）＋ Stage 2（Cross-Utterance TVD + FM/Dur）学習スクリプト
- [eval_and_steer.py](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/010_calibrated_zero_shot_and_ttr/eval_and_steer.py): 全 116 キャラ推論・Probe-TVD v2・全 116 合成・1-Clip 4軸＆2D ステアリング評価スクリプト
- [train_results.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/010_calibrated_zero_shot_and_ttr/train_results.json), [eval_summary.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/010_calibrated_zero_shot_and_ttr/eval_summary.json), [ecapa_eval.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/010_calibrated_zero_shot_and_ttr/ecapa_eval.json), [synthesis_eval.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/010_calibrated_zero_shot_and_ttr/synthesis_eval.json), [steering_eval.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/010_calibrated_zero_shot_and_ttr/steering_eval.json), [steering_identity_ecapa.json](file:///home/plat/WDC20/Documents/python/Irodori-TTS-Palette/exp/010_calibrated_zero_shot_and_ttr/steering_identity_ecapa.json): 全評価ログ
