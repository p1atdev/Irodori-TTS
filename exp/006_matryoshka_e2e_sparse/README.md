# 006: Scaled F0-Balanced Matryoshka E2E Sparse Dictionary (64 Macro `k=8` + 448 Fine `k=24`)

`exp/003`・`exp/004` の知見を統合し、以下 2 点を同時に検証した実験：
1. **コホート 2 倍化（F0 4帯域 × 40 = 160 joint キャラ）** により、`003` で残っていた低音男性キャラ（`Cyrus` 等）の性別反転を解消できるか？
2. **Matryoshka E2E 疎辞書（`MatryoshkaSparseDictionaryBank`）**：全 512 特徴を「64 個のマクロ声質パレット（`k=8`）」と「448 個の細部話者個性（`k=24`）」に階層分離し、入れ子損失 `0.35 * L(k=8) + 0.65 * L(k=32)` で直接学習することで、**わずか 8 特徴で粗い声質（性別・高さ・暖かさ）を再現しつつ、32 特徴で Dense 128D 以上の高忠実度を達成できるか？**

※ 未見 transfer 16 キャラは `003` と**完全同一**（データリークなし、直接比較可能）。

## 実行コマンド

```bash
source .venv/bin/activate
python -m exp.006_matryoshka_e2e_sparse.run
UV_CACHE_DIR="$PWD/.cache/uv" uv run --offline --with speechbrain python -m exp.lib.ecapa \
  --eval-json exp/006_matryoshka_e2e_sparse/synthesis_eval.json \
  --out-json exp/006_matryoshka_e2e_sparse/ecapa_eval.json
```

## `003` vs `006` 比較結果（同一の未見 16 transfer キャラ）

| モデル | Joint キャラ数 | 疎性 | Test FM MSE ↓ | ECAPA to Real ↑ | Top-1 (16人) ↑ | `Cyrus` ECAPA / F0 |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| `003 train_mean_k0` | 80 | k=0 | 0.8585 | 0.2657 | 6.25% (1/16) | 0.2569 / — |
| `003 dense_wc_128d` | 80 | dense (128) | 0.8117 | 0.4402 | 43.75% (7/16) | 0.3655 / 165 Hz |
| `003 posthoc_sae_encoder_k32` | 80 | k=32 | 0.8261 | 0.4031 | 31.25% (5/16) | 0.2778 / 149 Hz |
| `003 posthoc_sae_nnomp_token_k32` | 80 | k=32 | 0.8134 | 0.4446 | 43.75% (7/16) | 0.3282 / 155 Hz |
| `003 e2e_sparse_k32` (flat) | 80 | k=32 | 0.8154 | 0.4334 | 43.75% (7/16) | 0.1538 / 312 Hz |
| **`006 matryoshka_coarse_k8`** | **160** | **k=8 (64中8)** | **0.8191** | **0.3666** | **31.25% (5/16)** | **0.3645 / 141 Hz** |
| **`006 matryoshka_full_k32`** | **160** | **k=32 (8+24)** | **0.8117** | **0.4461** | **43.75% (7/16)** | **0.3710 / 147 Hz** |

## 主な成果と試聴確認

- **`matryoshka_full_k32` が全実験中ベストを更新**：Test FM MSE `0.8117`（Dense 128D と完全同率）、ECAPA to Real **`0.4461`**（Dense `0.4402`・NN-OMP `0.4446` を上回る）、死んだ特徴ゼロ（Macro **64/64**、Fine **448/448** 全活性）。
- **`Cyrus` を E2E 疎辞書で完全克服**：わずか 8 特徴の `matryoshka_coarse_k8` だけで深みのある男性声（141 Hz, ECAPA `0.3645`, Rank 3）、`matryoshka_full_k32` ではさらに力強い Cyrus らしい男性声（147 Hz, ECAPA `0.3710`, Rank 2）を実試聴で確認。
- **`k=8` 単独での高い表現力**：`matryoshka_coarse_k8` は **わずか 8 特徴**で `003 posthoc_sae_encoder_k32`（32特徴）の FM MSE（`0.8191` vs `0.8261`）を上回り、`agoat` (0.591, Rank 1), `ダビデ` (0.458, Rank 1), `cuttle` (0.581, Rank 1), `06_eroge_v2` (0.715, Rank 1) で既に Top-1 識別を達成。
