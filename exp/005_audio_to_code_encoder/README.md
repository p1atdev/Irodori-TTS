# 005: Zero-Shot Audio-to-Code Encoder + Fast Test-Time Refinement

任意の未見参照音声（1〜4クリップ）から `003` の正準 `W/C` コード空間→ `W` 重み付き NN-OMP 疎特徴（`k=32`）へ変換する手法を検証した実験。

## 比較手法（未見 16 transfer キャラ）

1. `zs_refiner4_nnomp_k32`: Irodori 凍結 `refiner` (mean+std, 1536D) → 5-fold CV Ridge → `C` → NN-OMP (`k=32`)
2. `zs_ecapa4_nnomp_k32`: オフライン ECAPA-TDNN (192D) → Ridge → `C` → NN-OMP (`k=32`)
3. `zs_fusion1/4_nnomp_k32`: Refiner + ECAPA 結合 → Ridge → `C` → NN-OMP (`k=32`)
4. **`zs_fusion4_refine30_nnomp_k32`**: ゼロショット予測を初期値に、凍結 `W` の下で **わずか 30 更新（0.59 秒/キャラ！）** の高速 Test-Time Refinement → NN-OMP (`k=32`)
5. 比較参照：`dense_wc_400step`（400 更新 Inversion 上限）、`native_ref_1clip`（Irodori 公式のネイティブ参照音声条件、編集不可）

## 結果（未見 16 キャラ・複数実録クリップ ECAPA 評価）

| 条件 | テスト時所要時間 | Test FM MSE ↓ | ECAPA to Real ↑ | Top-1 (16人) ↑ |
| --- | --- | ---: | ---: | ---: |
| `native_ref_1clip` (公式ネイティブ参照・編集不可) | 0s | — | **0.5270** | **62.5% (10/16)** |
| `dense_wc_400step` (400更新フル Inversion) | ~15s/char | **0.8117** | **0.4402** | **43.75% (7/16)** |
| `zs_fusion4_refine30_nnomp_k32` (**0.59s リファイン**) | **0.59s/char** | **0.8248** | **0.3061** | **31.25% (5/16)** |
| `zs_fusion4_nnomp_k32` (ゼロショット Ridge) | 0s | 0.8349 | 0.2558 | 6.25% (1/16) |
| `zs_refiner4_nnomp_k32` (ゼロショット Refiner Ridge) | 0s | 0.8354 | 0.2517 | 12.5% (2/16) |
| `zs_ecapa4_nnomp_k32` (ゼロショット ECAPA Ridge) | 0s | 0.8377 | 0.1839 | 6.25% (1/16) |

## 知見

- **80 キャラに対する静的 Ridge 回帰は `p >> n`（1536次元 vs 80人）で過適合・縮小過多**（`best_alpha=100`, `transfer_token_r2=-0.13`）となり、ゼロショット単独では声質が平坦化（実試聴でも確認）。真のゼロショット化には、600〜928 キャラ規模での実音声クロス発話 FM 学習（Perceiver Resampler → `C`/`z`）が必要。
- **一方で、凍結 `W` 下での 30 更新 Test-Time Refinement はわずか 0.59 秒/キャラ** と実用的に極めて高速で、Top-1 を `6.25% → 31.25%` へ即座に引き上げ、`agoat` (ECAPA `0.622`, Rank 1) や `Emilie` (`0.600`, Rank 1) では 400 更新の Dense さえ上回った。**「WebUI で任意 wav をアップロード → 2〜3 秒の高速リファイン（100〜150 更新）→ 疎特徴編集」** という実用 UX が十分に成り立つことが判明。
