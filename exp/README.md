# Experiments (`exp/`)

`outputs/` 以下の過去実験には依存せず、整理された形で新しい実験・検証を進めるためのワークスペース。

## 構成

- `exp/lib/`: 実験間で共有するクリーンなモジュール群（データセット読み込み、音声合成、音響評価、スパース符号化・因子分解など）。
- `exp/0XX_<name>/`: 各実験フォルダ。スクリプト・設定・結果サマリ JSON・レポート（`README.md`）を git 管理し、音声（`.wav`/`.flac`）や重み（`.pt`/`.safetensors`）などの大きなバイナリは `artifacts/` / `checkpoints/` に出力（`.gitignore` 対象、HDD配置）。
- 学習キャッシュは既存の SSD キャッシュ（`/home/plat/.cache/irodori-palette`）を参照し、出力・一時ファイルは HDD（本ディレクトリ配下）に配置する（[AGENTS.md](../AGENTS.md)）。

## 実験一覧

- `001_audio_eval_calibration`: Ground Truth 音声（同一キャラ vs 異なるキャラ）を用いた、Antigravity 側の音声知覚キャリブレーション（ブラインドテスト）。
- `002_sparse_inversion_pilot`: 低コスト小規模比較（Dense W/C + Post-hoc SAE [1層Encoder vs NNLS/IHT] vs End-to-End 疎辞書 Speaker Inversion）および生成音声の客観・聴感検証。
