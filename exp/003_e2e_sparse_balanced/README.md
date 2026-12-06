# 003: F0-Balanced Cohort + Bias-Free Annealed E2E Sparse Inversion vs Dense W/C + NN-OMP

`exp/002` の実試聴で判明した「女性声偏重コホート・共有バイアス・初期サポート固定・transfer 更新不足による低音男性声の再現失敗」を直接修正し、F0 4帯域バランス抽出＋オフライン ECAPA-TDNN（複数実録クリップ平均・16キャラ Top-1 識別率）で検証した実験。

## `002` からの変更点

1. **F0 4帯域均等コホート**（`exp/lib/f0_cohort.py`）:
   - `low_male (<175 Hz)`, `mid_low (175–235 Hz)`, `mid_high (235–295 Hz)`, `high_female (>=295 Hz)` から均等抽出。
   - Joint 80 キャラ（各帯域 20）、未見 transfer 16 キャラ（各帯域 4、`Cyrus`, `totter`, `アストルフォ`, `agoat` を必須採用）。
2. **`use_bias=False`＋ゼロ初期化＋フル勾配 STE＋Progressive TopK アニーリング**:
   - `SparseDictionaryBank`（`features=512, k=32, bottleneck_dim=128`）で序盤 25% を `k: 128 → 32` にコサイン減衰し、初期サポート張り付きを防止。
3. **学習量・LR 整合**: Joint 250 updates/char、Transfer 400 updates/char、`dense` と `e2e_sparse` で LR を完全一致（code/logit `0.01`, map/dict `0.001`）。
4. **全 16 未見キャラの合成＋複数実録クリップに対するオフライン ECAPA-TDNN 評価**（`exp/lib/ecapa.py`）。

## 実行コマンド

```bash
source .venv/bin/activate
python -m exp.003_e2e_sparse_balanced.run
python -m exp.003_e2e_sparse_balanced.synthesize_and_eval
UV_CACHE_DIR="$PWD/.cache/uv" uv run --offline --with speechbrain python -m exp.lib.ecapa \
  --eval-json exp/003_e2e_sparse_balanced/synthesis_eval.json \
  --out-json exp/003_e2e_sparse_balanced/ecapa_eval.json
```

## 定量結果（未見 16 transfer キャラ・4帯域バランス）

| 条件 | 疎性 | Test FM MSE ↓ | Dense 回復率 | Token R² | ECAPA to Real ↑ | ECAPA to Dense ↑ | Top-1 (16人) ↑ | 中央値 F0 誤差 (半音) ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_mean_k0` | k=0 | 0.8585 | 0.0% | — | 0.2657 | 0.3972 | 6.25% (1/16) | 3.72 |
| `dense_wc_128d` | dense (128) | 0.8117 | 100.0% | 1.0000 | 0.4402 | 1.0000 | **43.75% (7/16)** | 2.87 |
| `posthoc_sae_encoder_k32` | k=32 | 0.8261 | 69.2% | 0.5067 | 0.4031 | 0.7615 | 31.25% (5/16) | 3.36 |
| **`posthoc_sae_nnomp_token_k32`** | **k=32** | **0.8134** | **96.4%** | **0.9011** | **0.4446** | **0.9274** | **43.75% (7/16)** | 3.12 |
| **`e2e_sparse_k32`** | **k=32** | **0.8154** | **92.1%** | — | **0.4334** | 0.7335 | **43.75% (7/16)** | **2.70** |

## 実試聴による確認

- **`W` 重み付き NN-OMP の決定的な効果**：
  - 同一の凍結 SAE 辞書のまま 1 層 Encoder を `W` 重み付き NN-OMP に置換するだけで、未見 16 キャラの Token R² が `0.5067 → 0.9011`、ECAPA が `0.4031 → 0.4446`（Dense 128D `0.4402` を上回る）、Top-1 が `31.25% → 43.75%` へ向上。
  - 例：`stward`（穏やかな青年男性）は 1 層 Encoder で完全に女性声（293 Hz, ECAPA 0.082, Rank 15）へ崩壊したが、NN-OMP では原音に近い男性声（155 Hz, ECAPA 0.476, Rank 1）へ完全復元。
  - `002` で完全に失敗していた `Cyrus` も、`posthoc_sae_nnomp_token_k32` で自然な低音男性声（155 Hz, ECAPA `0.076 → 0.3282`, Rank 2/16）に大幅改善。
- **`e2e_sparse_k32`（End-to-End 疎辞書）の飛躍**：
  - 死んだ特徴ゼロ（joint **512/512** 活性、transfer **255/255** が joint と 100% 共有）。
  - `totter`（92 Hz 重低音男性）、`stward`（Rank 1, ECAPA **0.5515**）、`ガウェイン`（Dense/NN-OMP が女性声に崩れたのに `e2e_sparse` は 124 Hz 低音男性で Rank 3）、`ダビデ`（Rank 1）、`アストルフォ`（ECAPA **0.5450**）を `k=32` で明瞭に再現。
  - 一方、80 キャラ規模では低音帯がまだ 20 人のみのため、`e2e_sparse` は `Cyrus` 1 名で、`dense/nnomp` は `ガウェイン` 1 名でそれぞれ性別反転が残った（コホート拡大または音声エンコーダ初期値で解消見込み）。
