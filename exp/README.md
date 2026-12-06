# Experiments (`exp/`)

`outputs/` 以下の過去実験には依存せず、整理された形で新しい実験・検証を進めるためのワークスペース。

## 構成

- `exp/lib/`: 実験間で共有するクリーンなモジュール群（データセット読み込み、音声合成、音響評価、スパース符号化・因子分解など）。
- `exp/0XX_<name>/`: 各実験フォルダ。スクリプト・設定・結果サマリ JSON・レポート（`README.md`）を git 管理し、音声（`.wav`/`.flac`）や重み（`.pt`/`.safetensors`）などの大きなバイナリは `artifacts/` / `checkpoints/` に出力（`.gitignore` 対象、HDD配置）。
- 学習キャッシュは既存の SSD キャッシュ（`/home/plat/.cache/irodori-palette`）を参照し、出力・一時ファイルは HDD（本ディレクトリ配下）に配置する（[AGENTS.md](../AGENTS.md)）。

## 実験一覧

- `001_audio_eval_calibration`: Ground Truth 音声（同一キャラ vs 異なるキャラ）を用いた、Antigravity 側の音声知覚キャリブレーション（ブラインドテスト）。
- `002_sparse_inversion_pilot`: 低コスト小規模比較（Dense W/C + Post-hoc SAE [1層Encoder vs NN-OMP] vs End-to-End 疎辞書 Speaker Inversion）および生成音声の客観・聴感検証。
- `003_e2e_sparse_balanced`: F0 4帯域バランス抽出（joint 80 / transfer 16）＋バイアス除去・Progressive TopK アニーリング E2E 疎辞書＋オフライン ECAPA-TDNN（16キャラ Top-1 識別率）検証。
- `004_feature_steering_benchmark`: `003` の 2 辞書（E2E 疎辞書 vs Post-hoc SAE + NN-OMP）の自動音響プロービングと因果ステアリング（単一特徴掃引）の定量・試聴比較。
- `005_audio_to_code_encoder`: 任意参照音声（Refiner / ECAPA）からのゼロショット `C` 予測＋0.59秒/キャラの超高速 Test-Time Refinement の検証。
- `006_matryoshka_e2e_sparse`: F0 均等 160 キャラへのスケール拡大＋Matryoshka E2E 疎辞書（64 マクロ特徴 `k=8`＋448 細部特徴 `k=24`）の検証。
- `007_disentangled_matryoshka_steering`: 平均アンカー `μ_0`＋Soft RMS Calibration＋Stop-Gradient 残差階層＋部分空間直交化＋非負 Concept-Pair 誘導による Disentangled Matryoshka 疎辞書の厳密アブレーション（32 未知キャラ / 116 キャラ ECAPA ギャラリー＋2文×2seed 厳密加法ステアリング）。
- `008_fullscale_disentangled_dictionary`: 全 928 学習キャラ正準 Disentangled Matryoshka 辞書（学習可能 `delta_bias`＋RMS テザー＋実効トークン空間直交化＋Pole Winner Gating＋有声限定 2 次逐次直交化 4 軸＋帯域逆頻度勾配重み付け＋空キャプション整合）の構築と、全 116 Validation キャラ評価＋全 4 双極軸 Signed Bipolar Slider & 2D 複合ステアリング検証。
- `009_zero_shot_encoder_and_distillation`: 凍結 `008` 正準辞書上での 1 クリップ・文字起こし不要 Zero-Shot Encoder（`PaletteZeroShotEncoder`, 9.2 ms/話者）＋ Cross-Utterance Teacher Velocity Distillation ＋ 20-step Probe-TVD Test-Time Refinement（824 ms/話者）の全 116 Validation キャラ・1-Clip 直接ステアリング検証。
- `010_calibrated_zero_shot_and_ttr`: `009` 監査で特定された2つの数理バグと Fine 崩壊を解消した較正 Zero-Shot Encoder（Antisymmetric Bipolar Head＋Listwise Support＋InfoNCE＋RMS 正規化, `3.24 ms/話者`, 4軸プロービング $r=0.89\text{--}0.95$）＋ Probe-TVD v2（`573.7 ms/話者`, `keep_f=18.64/24`, 全サブセット厳密改善）＋ 1-Clip 4軸＆2D 複合ステアリング検証。
- `011_final_test_eval_and_palette_api`: 封印していた完全未知 `sae_split="test"`（116 キャラ）の単発ロック最終ベンチマーク（6 システム層別＋95% ブートストラップ CI＋240-round Oracle 上限＋決定論的 4 帯域 1-Clip 4 軸＆2D ステアリング）および実用 Python API（`exp/lib/palette_api.py`）・CLI（`cli.py`）パッケージ化。
