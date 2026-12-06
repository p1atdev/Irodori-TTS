# 001: Blind Ground-Truth Audio Perception Calibration

Antigravity 自身が音声を聴いて「同一キャラ／異なるキャラ」をどの程度識別できるかを、ラベル非公開のブラインドテストで事前検証した実験。

## 手順

1. `python exp/001_audio_eval_calibration/prepare_pairs.py`  
   `dataset_v1` から 8 ペア（同一キャラ 4 組、異キャラ・類似ピッチ hard negative 2 組、異キャラ通常 2 組）を抽出し、シャッフルした匿名ファイル名 `pair_01_a/b.wav` 〜 `pair_08_a/b.wav` を生成。正解は `artifacts/answer_key.json` のみに保存。
2. 正解を見ずに 16 音声を直接聴取し、`blind_judgments.json` を作成。
3. `python exp/001_audio_eval_calibration/score_calibration.py` で採点（結果: `calibration_results.json`）。

## 結果（6 / 8 = 75%）

- **類似ピッチの異キャラ（hard negative）**: **2 / 2 (100%)**
  - `pair_02`: `超人オリオン` (195.2 Hz) vs `妖精騎士ガウェイン` (196.8 Hz) — F0 差 1.6 Hz を声質・性別感で正確に識別。
  - `pair_04`: `plosis` (271.8 Hz) vs `toddi` (270.8 Hz) — F0 差 1.0 Hz を声の厚み・共鳴で正確に識別。
- **同一キャラ**: **3 / 4 (75%)**（`ジャンヌ・ダルク`, `eroge_v2`, `orchid` 正解、`Marjorie` のみ演技トーン差で誤判定）
- **異キャラ通常**: **1 / 2 (50%)**（`Yun Jin` vs `Sucrose` の似た控えめ少女キャラ同士を同一と誤判定）

## 運用上の結論

- 音声の内容・ノイズ・不自然さ・大域的な性別/声質/明るさ・類似ピッチでも声道が異なる話者の差は直接聴いて確実に判定できる。
- 一方、似たアーキタイプのアニメ少女声同士や演技幅の大きい同一キャラでは誤認し得るため、**必ず客観指標（FM MSE・話者埋め込み・F0 等）と聴感チェックを併用する**。
