# 002: Low-Cost Sparse Inversion Pilot

`outputs/` に一切依存せず、`exp/lib/` 上で以下 2 つの仮説を低コスト（48 joint キャラ + 16 未見 transfer キャラ、200 updates/char、約10分）で対照比較した実験。

1. **仮説A（推論時 NN-OMP による償却ギャップ解消）**: 同じ凍結 Post-hoc SAE 辞書（`k=16`）のまま、1層 ReLU+TopK Encoder を `W` 重み付きトークン空間 NN-OMP に置き換えるだけで未見キャラ再現が大幅改善するか？
2. **仮説B（End-to-End 疎辞書 Speaker Inversion）**: 密な `C` を学習してから後付け SAE を当てる代わりに、最初から非負疎コード `z >= 0 (k=16)`＋単位ノルム共有辞書 `D` を凍結 DiT の FM＋Duration 損失で直接共同学習すると、少数特徴での未見汎化・編集性が改善するか？

## 実行コマンド

```bash
source .venv/bin/activate
python -m exp.002_sparse_inversion_pilot.run
python -m exp.002_sparse_inversion_pilot.synthesize_and_eval
```

## 主な定量結果（未見 16 transfer キャラ・held-out test 発話）

| 条件 | 疎性 | Test FM MSE ↓ | Total Loss ↓ | Duration MAE ↓ | Dense 回復率 | Token R² (vs Dense) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `mean_bias_k0` | k=0 | 0.8811 | 0.8820 | 24.34 | 0.0% | — |
| `dense_wc_128d` | dense (128) | 0.8495 | 0.8503 | 21.65 | 100.0% | 1.0000 |
| `posthoc_sae_encoder_k16` | k=16 | 0.8580 | 0.8589 | 25.69 | 73.1% | 0.5512 |
| `token_sae_encoder_k16` | k=16 | 0.8553 | 0.8560 | 22.08 | 81.6% | 0.5965 |
| `posthoc_sae_nnomp_code_k16` | k=16 | 0.8538 | 0.8545 | 21.27 | 86.4% | 0.7741 |
| `posthoc_sae_nnomp_token_k16` | k=16 | 0.8527 | 0.8534 | 22.56 | 89.9% | **0.8353** |
| **`e2e_sparse_k16`** | **k=16** | **0.8510** | **0.8516** | **17.44** | **95.3%** | — |

## 試聴で確認された重要知見

- **NN-OMP の効果は聴感でも明確**：`アストルフォ`・`agoat` ともに 1層 Encoder (`posthoc_sae_encoder_k16`) では声色が平坦化・汎用化したが、同じ辞書のまま `posthoc_sae_nnomp_token_k16` に変えるだけで `dense_wc_128d` と聴き分けがつかないレベルまで声質を回復した。
- **`e2e_sparse_k16` の音質と編集性**：`アストルフォ`・`agoat` では破綻ゼロの明瞭な音声で元キャラの明るさ・柔らかさをよく再現。さらに `アストルフォ` に低音キャラの上位3特徴を加算する単一/少数特徴編集で、音声品質を崩さず F0 が `386 Hz → 319 Hz (-67 Hz)` へ自然に低下することを確認。
- **試聴で見つかった重大な課題（低音男性キャラ `Cyrus`）**：48キャラ小規模コホート（女性声偏重）＋200更新では、`Cyrus`（142 Hz の重低音男性）を `dense_wc_128d` も `e2e_sparse_k16` も再現できず女性〜中性寄りの声に崩れた。また Irodori の `refiner_cos` は異性間でも `>0.82` が出てしまい、外部話者認証モデル（ECAPA / `litagin char` 等）＋男女・ピッチ層化サンプリングが不可欠であることが判明。
