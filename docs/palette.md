# Palette のデータ準備と学習

対象は `Aratako/Irodori-TTS-v4.1-Small` の通常の RF モデル。元モデルは凍結し、参照音声の refiner・speaker_norm・先頭平均トークン追加後に Resampler を挿入する。

## 環境・保存先

```bash
export UV_CACHE_DIR="$PWD/.cache/uv"
export IRODORI_PALETTE_CACHE="$HOME/.cache/irodori-palette"
uv sync --extra cu128 --extra dev
```

`IRODORI_PALETTE_CACHE` または各コマンドの `--cache-root` でSSD上の場所を指定する。この端末では `/home/plat/.cache/irodori-palette` がNVMe SSD上。`/tmp` はtmpfsなのでSSDの代わりに使わない。

SSDには音声の選別済みコピー、公式モデル重み、参照latent・refiner出力、疑似教師latent・テキスト特徴、SAE入力を保存する。ダウンロード・音声デコードは学習ループの外で行う。学習ループはSSDのsafetensorsを読み、小さなLRUキャッシュも使用する。FM損失を使わないSAE学習では、補助損失用の発話長予測ヘッドだけをロードする。実験003のFM付きSAEでは凍結DiTもロードし、SAEへ勾配を返す。

取得した候補音声・出典・manifestはリポジトリの `data/palette/dataset/` に保持する。学習checkpoint・ログは指定した `--output` に保存する。以下のコマンドではこれもSSD上に配置する。チェックポイント保存時以外のHDDアクセスは学習に必要ない。SSDは8 GiB、checkpoint保存先は2 GiBの空きを残すよう事前確認し、不足時は必要量を表示して停止する。

## データセット

```bash
uv run --no-sync python prepare_palette_dataset.py
```

- eroge_v2 600件、Arknights・FGO・Genshin 各200件。
- OOPPEENNは混ぜない。話者の単位は作品＋キャラクターで、声優では統合しない。
- 異なる作品・キャラから1件ずつ選び、足りない場合のみ2件目。最大2件を超えない。
- キャラID欠損・既知の汎用話者ラベルを除外。衣装などのID差はFGOの日本語名の完全一致、Arknightsのキャラ識別子、`configs/palette_characters.json` の明示的対応でまとめる。未判明の別名まですべて解決した保証はない。
- 2〜20秒、無音でない、デコード可能な音声を選択。フルスケールに達する音声は除外し、保存時のクリッピングを避ける。保存形式は元サンプルレート・チャンネル数のFLAC PCM24で、デノイズ・切り詰め・音量変更は行わない。元波形の完全一致も検出する。再圧縮・切り出し違いの網羅的な検出や、新規取得分の全件試聴・ASR照合は行っていない。
- キャラ単位で80%／10%／10%に分割。生成用テキストもsplitごとに分離する。
- 音声内蔵Parquetは先頭2 shardのメタデータを音声なしで調べ、選択音声を含むrow groupだけ取得する。全コーパスからの一様抽出ではない。

データセットのrevision、元ファイル・行番号、キャラの対応、ハッシュ、分割、選別設定を保存する。設定を変える場合は新しい `--output` を指定する。同じ設定での再実行は取得済み候補を再利用する。取得済み候補にキャラ除外・品質ルールを適用し直す場合のみ `--reselect` を使う。manifestが変われば別のキャッシュとして保存される。

別SSDへ移す場合は `--stage-only --cache-root /path/on/ssd` で選別済み音声を再配置する。manifest内部の音声・キャッシュパスは相対パス。キャッシュの中身を変更せずに設定だけ変更すると、入力fingerprintの照合で混同を防ぐ。

## 参照特徴と疑似教師の準備

```bash
uv run --no-sync python prepare_palette_cache.py references
uv run --no-sync python prepare_palette_cache.py pseudo
```

`references` は公式DACVAEの決定的な平均latentと、元モデルの参照特徴を保存する。codecの音量処理は元実装と同じ `normalize_db=-16`。モデル・codecは初回にrevisionを固定し、重みのSHA-256も保存する。

`pseudo` は各参照に対して異なるテキスト2件を選び、元モデルで32ステップ・joint CFG 3の音声latentを生成する。保存するのは最終latentと条件特徴で、生成wavや途中の軌跡は保存しない。発話長は元モデルの予測から2〜12秒に制限する。テキスト一覧は `configs/palette_texts.json`。少数の共通テキストを使う初期実験であり、言語内容全般への汎化評価ではない。

出力は設定・入力のハッシュ別に保存され、再実行時は完了分をスキップする。`--limit 12` などで小さな動作確認もできるが、不完全キャッシュは明示的にマークされる。通常の学習は不完全キャッシュを拒否する。

## Resampler の学習

```bash
uv run --no-sync python train_palette.py \
  --config configs/palette_resampler.yaml \
  --output "$IRODORI_PALETTE_CACHE/runs/resampler"
```

8トークン・768次元・2層を初期設定とする。先頭トークンは元の平均トークンに残差を加え、発話長予測で使う位置を維持する。

疑似教師の最終latentを `x0` とし、毎ステップ新しいnoiseとtを引いて `x_t=(1-t)*x0+t*noise` を作る。同じx_t・t・テキストを元の参照特徴とResampler出力でそれぞれ評価し、velocityのMSEを取る。noise−x0を教師にする単純なflow lossとは区別する。発話長予測と先頭トークンのMSEも補助損失にする。

元モデルのteacher/studentは同じ凍結重みを共有する。teacherのみ `no_grad`、studentでは凍結DiTを通してResamplerまで勾配を返す。現在の設定はbf16・batch 16・勾配蓄積なし（設定値1）・activation checkpointingなし・20,000更新。実効バッチサイズは16で、検証には固定64ペア（4バッチ）を使う。元モデル重みをoptimizerへ渡さない。長い音声などでメモリが不足する場合は、DiTをevalのままcheckpointingを有効にできる。

### バッチサイズと速度

RTX 4070 Ti SUPER / 16 GBで、同じ1,024学習ペアを使って計測した。各設定は別プロセスで8更新のウォームアップ後に測定し、SSDキャッシュの読み込み・padding・teacher/student・backward・optimizer更新を含む。モデル読込・評価・checkpoint保存は含まない。VRAMは全データからlatent・テキスト・参照特徴それぞれの最大長を含むバッチでも確認した。

| バッチ | Checkpointing | ペア/秒 | 秒/更新 | 最大割り当てVRAM（GiB） |
| ---: | :---: | ---: | ---: | ---: |
| 8 | あり | 96.0 | 0.083 | 1.16 |
| 8 | なし | 124.9 | 0.064 | 2.44 |
| 16 | なし | 125.5 | 0.127 | 4.00 |
| 32 | なし | 105.3 | 0.304 | 7.11 |
| 64 | あり | 75.2 | 0.852 | 3.02 |
| 128 | あり | 73.0 | 1.753 | 5.15 |

バッチ64・128はcheckpointingなしだと、VRAMの90%を上限にした試験でOOMになった。表のVRAMはPyTorchの割り当て量で、allocatorの予約量やGPU全体の使用量とは異なる。バッチ8・checkpointingなしの予約量は約2.80 GiBだった。

今回のデータ・実装ではバッチ8〜16で速度が頭打ちになり、32以上は遅くなった。この結果を受け、ユーザー指定でバッチ16・checkpointingなし・20,000更新を採用した。学習率は1e-4を維持し、延べ320,000ペアを処理する。処理速度の測定だけから学習品質の同等性は判断しない。

再計測用のコマンド（実データを使う速度・メモリ試験で、学習checkpointは保存しない）:

```bash
uv run --no-sync python benchmark_palette.py \
  --batch-sizes 8 16 32 64 128 --checkpointing both --samples 1024 \
  --output data/palette/batch_sweep.json
```

全10設定の記録は `data/palette/batch_sweep.json`。有力なバッチ8・16をそれぞれ4,096ペアでも再測定し、126.72／126.75ペア/秒とほぼ同速だった（`data/palette/batch_sweep_confirm.json`）。バッチ16の1更新は約0.126秒で、20,000更新の学習部分は約42分と見積もられる。モデル読込・評価・保存・W&B送信は別途必要。

## SAE の学習

Resampler学習完了後、そのcheckpointでSAE用入力を固定する。

```bash
uv run --no-sync python prepare_palette_cache.py features \
  --resampler "$IRODORI_PALETTE_CACHE/runs/resampler/last.pt"

uv run --no-sync python train_palette.py \
  --config configs/palette_sae.yaml \
  --output "$IRODORI_PALETTE_CACHE/runs/sae"
```

8×768をflattenし、16,384特徴・非負TopK（k=64）で再構成する。batch 16・勾配蓄積なし・5,000更新・学習率2e-4とする。先頭トークンもSAEの対象。decoderの各基底はforward内で単位長に正規化し、optimizer更新後にパラメータを直接正規化しない。decoderバイアスは学習splitの平均で初期化する。再構成、先頭トークン、発話長予測の損失を使う。

validation損失、velocityの相対誤差、SAEのL0・未使用特徴の割合などをJSONLへ記録する。`train/unused_feature_fraction` は学習開始以来一度も使われていない割合で、最終重みでの未使用率ではない。16,384特徴は1,200参照に対して大きな初期仮説であり、特徴数・kの比較は設定を複製して行う。

### 002: AuxK付きSAE

`configs/palette_sae_auxk.yaml` は最初のResamplerによる固定済み特徴をそのまま使い、SAEだけを同じseed・batch 16・5,000更新で初期化から学習する。前回のSAEを追加学習する設定ではない。W&B名は `002_sae_auxk`。最初の実験の名前は `001_resampler` と `001_sae`。

```bash
uv run --no-sync python train_palette.py \
  --config configs/palette_sae_auxk.yaml \
  --output "$IRODORI_PALETTE_CACHE/runs/002_sae_auxk"
```

[TopK SAE論文のAuxK](https://cdn.openai.com/papers/sparse-autoencoders.pdf#page=18)を参考に、通常のTopKで最近使われていない特徴から最大512個を選び、`入力 − 通常の再構成` の残差を予測する。残差ターゲットはdetachし、補助decoderにはバイアスを加えない。通常の再構成MSEと同じ単位で計算した補助MSEを係数1/32で加える。推論時のk=64は変更しない。

未使用期間は1,920参照（train 960件を2周、batch 16で120更新）とする。8トークンをflattenした1参照を1件と数え、繰り返し提示もカウントする。期間はバッチ境界で更新し、通常のTopKで正の活性があった特徴だけをリセットする。AuxKだけで活性化してもリセットしない。現在のバッチで通常のTopKに入った特徴は補助側から除外する。最初の120更新はウォームアップとなり、条件を満たす特徴が出るまで補助損失は0。ReLU前の値が常に非正の特徴を必ず復活させる仕組みではない。

`train/auxk_mse`・`auxk_weighted_loss`・`auxk_l0`・`auxk_eligible_features`、直近期間の `train/recent_dead_feature_fraction` を記録する。`train/base_loss` とvalidation損失は前回と同じ目的関数で比較できる。validationではAuxKを計算せず、活動履歴も更新しない。`validation/inactive_feature_fraction` は評価した参照内で一度も活性化しなかった特徴の割合で、全データでの死亡率とは異なる（今回の設定ではvalidation全120件を評価）。

活動履歴はcheckpointの `feature_activity` に保存し、再開時に復元する。従来モデルのstate_dictや推論形式は変更しない。補助設定の変更や、活動履歴を欠いたAuxK checkpointでの再開はエラーにする。基準実験の `palette_sae.yaml` ではAuxKは無効。

今回のSAE単独バックグラウンド実行のサービス名・SSD出力先・設定・検証結果は `data/palette/active_sae_run.json` に記録する。出力先の `train.log`・`metrics.jsonl`・`wandb.json` から進捗を確認できる。最初の2段階学習の記録は `data/palette/active_run.json` に残す。

両段階とも `schedulefree.RAdamScheduleFree` を使い、外部scheduler/warmupは付けない。評価・保存前にはoptimizerもevalへ切り替える。`last.pt` にeval重み、optimizer、データ順序、RNGを保存する。評価は100ステップごと、保存は1,000ステップごとと終了時に行い、大きいSAE checkpointの書き込み頻度を抑える。`--save-every` で変更できる。

optimizerの切り替えは [Schedule-Free公式の利用手順](https://github.com/facebookresearch/schedule_free#how-to-use) に従う。

```bash
uv run --no-sync python train_palette.py \
  --config configs/palette_resampler.yaml \
  --output "$IRODORI_PALETTE_CACHE/runs/resampler" \
  --resume "$IRODORI_PALETTE_CACHE/runs/resampler/last.pt" --max-steps 40000
```

両段階ともW&Bを標準で有効にし、`wandb_project: irodori-palette` に送信する。run名は `train.wandb_name` で指定でき、省略時は出力ディレクトリ名を使う。各出力先の `wandb.json` にrun ID・名前・URLを保存する。学習と検証を同じoptimizer stepで別々に送信できるよう、横軸には独自の `step` 指標を指定する。test splitは学習・validationループから参照しない。

### 003: 4トークン・8,192特徴・TopK 16・FM付きSAE

`configs/palette_resampler_003.yaml` と `configs/palette_sae_003.yaml` を使い、両段階を初期化から学習する。Resamplerは先頭のsummaryトークンを含めて合計4個。SAEは4×768次元を8,192特徴・非負TopK 16で再構成する。TopKは参照全体で最大16特徴であり、トークンごとに16個ではない。

batch 16・勾配蓄積なし・bf16・checkpointingなしを維持し、Resamplerは20,000更新／学習率1e-4、SAEは5,000更新／学習率2e-4。optimizerはどちらもRAdamScheduleFree。SAEのAuxKは実験002と同じ係数1/32・最大512特徴・未使用期間1,920参照とする。

SAEでは既存の疑似教師latent `x0` から `x_t=(1-t)*x0+t*noise` を作り、再構成した4トークンを条件に凍結DiTが予測するvelocityと `noise−x0` のMSEを加える。paddingを除き、各音声内で平均してからバッチ平均を取る。`t` は標準正規乱数のsigmoidを[0.001, 0.999]に制限する。Resamplerのteacher-velocity一致損失とは異なる通常のFM目的関数であり、Resampler側の目的関数は従来どおり。

SAEの総損失は `再構成MSE + 0.1×summary MSE + 0.1×duration MSE + 1.0×FM MSE + (1/32)×AuxK MSE`。validationではAuxKのみ除外する。`fm_mse`・`fm_nmse`・`fm_weighted_loss` をW&BとJSONLに記録する。凍結DiTのパラメータはoptimizerに含めず、forwardの勾配経路を通してSAEだけを更新する。

SAEが使う疑似教師は、従来のduration損失と同じ「各参照の最初の1件」を固定して選ぶ。trainは960参照、validationは120参照。各更新でnoiseとtは引き直し、validationでは乱数を固定する。参照と疑似教師のキャッシュIDの一致を検査し、旧8トークンの特徴との取り違えも拒否する。

```bash
uv run --no-sync python run_palette_pipeline.py \
  --resampler-config configs/palette_resampler_003.yaml \
  --sae-config configs/palette_sae_003.yaml \
  --output "$IRODORI_PALETTE_CACHE/runs/003_4tokens_sae8192_k16_fm"
```

パイプラインは20,000更新後のResamplerの `last.pt` から特徴を生成し、その実験の `features.json` に保存先を記録する。SAEへこのパスを `--feature-pointer` で渡すため、共通キャッシュの従来の `features.json` を上書きしない。単独で特徴生成・SAE学習を実行する場合も、両コマンドに同じ `--feature-pointer /absolute/path/features.json` を渡す。

両段階で従来の `last.pt` に加え、validationの総損失が最小になった `best.pt` とその値・stepを記録した `best.json` を保存する。いずれのcheckpointもScheduleFreeのeval重みと再開用状態を含む。特徴生成に使うのは最終Resamplerであり、bestへ自動で切り替えない。実験003の実行先・サービス・事前検証の記録は `data/palette/active_run_003.json`。W&B名は `003_resampler_4tokens` と `003_sae_8192_k16_fm`、projectは `irodori-palette`。

## バックグラウンドでの連続実行

`run_palette_pipeline.py` はResampler学習、完了checkpointから全参照のSAE用特徴生成、SAE学習を順に実行する。開始時に両設定を出力先へコピーする。いずれかが失敗すると後続を止め、`status.json` に失敗した段階を記録する。同じ出力先での二重起動は拒否する。

```bash
uv run --no-sync python run_palette_pipeline.py \
  --output "$IRODORI_PALETTE_CACHE/runs/experiment-01"
```

会話終了後も継続する今回の実行はユーザーsystemdサービスとして起動した。サービス名とSSD出力先は `data/palette/active_run.json` に記録する。出力先には `pipeline.log`、`resampler.log`、`features.log`、`sae.log` と、各段階のcheckpoint・JSONLメトリクスが保存される。W&Bでは同じgroup名で2段階をまとめる。サービスは自動再起動せず、再開が必要な場合は保存済みcheckpointを使う。

## 推論と動作確認

```bash
uv run --no-sync python infer_palette.py \
  --reference /absolute/path/reference.wav \
  --text '今日は少し早めに出かけることにしました。' \
  --resampler "$IRODORI_PALETTE_CACHE/runs/resampler/last.pt" \
  --sae "$IRODORI_PALETTE_CACHE/runs/sae/last.pt" \
  --output outputs/palette/example.wav
```

`--sae` を省略するとResamplerのみ。`--feature 42=3.5` のように特徴の非負活性値を指定できる。特徴番号が声質・速度・感情の何に対応するかは学習後の検証が必要。SAEと異なるResampler checkpointを組み合わせるとエラーになる。

```bash
uv run --no-sync python -m pytest tests/test_palette.py -q --basetemp=data/palette/test_tmp
uv run --no-sync python verify_palette.py
```

テストはpadding不変性、疎性、特徴編集、凍結DiT経由の勾配とcheckpointing、発話長補助損失、ScheduleFree再開、キャラ分割、キャッシュ範囲・容量検査を対象にする。実GPUでの短い学習は `--max-steps 3 --accumulation 1 --eval-batches 2` などで実行できる。部分キャッシュで試す場合のみ `--allow-partial` を追加する。

`verify_palette.py` はGPUを使わず、全参照・疑似教師の件数、splitの対応、キャッシュの作成条件、全tensorの形状・有限値を確認する。通常のv4.1 Small向けの32次元latent・768次元参照・512次元テキストを対象にする。

## SAE特徴編集WebUI

```bash
UV_CACHE_DIR="$PWD/.cache/uv" uv run --no-sync python gradio_app_palette.py
```

ブラウザで http://127.0.0.1:7862 を開く。`data/palette/active_run.json`、`active_sae_run.json`、`active_run_003.json` などの連番実験の記録から学習済みモデルを読み取る。`001_sae`・`002_sae_auxk` に加え、`003_sae_8192_k16_fm`（5,000 step）と `003_sae_8192_k16_fm_best`（validation最良、4,800 step）を選択できる。

003はいずれも学習時と同じ20,000 stepの4トークンResamplerと組み合わせる。モデル切り替え時には特徴編集をリセットし、特徴インデックスの上限も更新する（003は0〜8,191、001/002は0〜16,383）。参照音声からの抽出は003では16特徴。音声なしでの直接指定・編集前後の生成比較も利用できる。モデルを新しく追加した場合はWebUIを再起動し、ブラウザを再読み込みする。

#### キャラコードSAEで生成する

「音声を生成」で `024_C256_600_SAE1024_k32_best` を選び、キャラクター名を検索して選択すると、32個の活性特徴が表に入る。読み上げる文章を入力して「この特徴で生成」を押す。特徴の強度変更・追加・リセットと、同じseedでの編集前後比較が使える。「編集前」は選択したキャラのSAE再構成音声。特徴インデックスは0〜1,023。

「抽選する特徴数」に個数を入力し、「特徴をランダム抽選」を押すと、その数の特徴で編集を始められる。初期値の32個では、各特徴が選ばれる確率は学習600キャラでその特徴が発火した割合に等しい。個数を変えると、発火頻度に比例するように選択確率を調整する（上限100%）。1個から学習中に発火した全特徴まで重複なく選べる。強度は各特徴の正の実測値から抽選する。もう一度押すと再抽選し、「開始時の値に戻す」は直近の抽選結果に戻す。生成設定JSONには抽選時と編集後の特徴・強度を保存する。

600人の固定Wコードで学習したSAEの検証最良（900ステップ）を使用する。SAEが復元した256次元コードを共有行列Wで8個の話者トークンに変換する。選択できる924人は、固定Wでコードを学習した664人、過去の比較用4人、Wと共同学習した256人。

実験出力からWebUI用の重みを再作成するには、リポジトリ直下で `uv run --no-sync python prepare_palette_speaker_codes.py` を実行する。`outputs/speaker_inversion/*/webui/*.palette.safetensors` にあるモデルは起動時に読み取られ、一覧から選択できる。

**600キャラの W/C モデル**は `031_WC600_非線形GELU`と `031_WC600_線形`。キャラクターを選ぶと、そのキャラの128個の中間活性が絶対値順に表示される。表の「生成に使う強度」は負の数も指定できる。0にすると、そのユニットの寄与が消える。キャラ固有のスキップ経路は常に生成に含まれる。「開始時の値に戻す」で元の声に戻せる。共同学習600キャラに加え、両モデルとも1,000更新した追加12キャラ（鍾離・チェンなど）を選択できる。モデルの再作成は `UV_CACHE_DIR="$PWD/.cache/uv" uv run --no-sync python prepare_palette_wc.py`。

W/Cモデルでも「抽選する特徴数」を1〜128に設定できる（初期値32）。「特徴をランダム抽選」は、共同学習600キャラで絶対値が上位K個に入った頻度に従って、重複なくK個を選ぶ。各強度はそのユニットが上位K個に入ったときの実測値から符号付きで抽選する。残りのユニットは0。選択中のキャラのスキップ経路にこの中間活性を足して生成する。キャラ未選択時は基準キャラも600キャラから抽選して表示する。「開始時の値に戻す」で直近の抽選結果に戻せる。

**600キャラの W/C に対するコードSAE**は `032_WC600_非線形GELU_SAE1024_k32`（初期選択）と `032_WC600_線形_SAE1024_k32`。同じ612キャラを選択できる。各モデルは1,024特徴のうち32個から256次元のキャラコードを復元し、対応するW/Cモデルのスキップ経路と残差分岐を通して8個の話者トークンを生成する。「編集前」でSAE再構成を聴ける。元のキャラコードと聴き比べるには、対応する031モデルを選び、同じ文章とseedで生成する。

### 未学習キャラの特徴探索

「特徴を探索」タブでは、キャラごとによく活性化する特徴と、特徴ごとによく活性化するキャラを双方向に表示する。表の行を選ぶと反対側の一覧へ移動でき、各キャラの参照音声・別発話を試聴し、音声ごとの活性値と書き起こしも確認できる。

「発火頻度の統計・グラフ」には、発火回数の上位20インデックス、0回も含めた全特徴の発火回数分布（特徴数は対数軸）、全インデックスの発火回数を表示する。モデル・データ範囲・出典の変更に連動し、ホバーで回数と割合、ドラッグで拡大を確認できる。発火は1音声につき特徴の値が正なら1回と数え、発火率は対象音声数を分母とする。音声ごとの重みは同じで、キャラ単位の均等重みではない。未発火数は選択範囲内の観測であり、学習全体の死んだニューロン数を表すものではない。

```bash
uv run --no-sync python prepare_palette_explorer.py
```

既存の `evaluate_palette.py` の出力を使用し、モデル・ResamplerのSHA-256を照合してからSSDの `webui/explorer/` に配置する。訓練キャラを除外し、test 120キャラ・136音声、validation 120キャラ・138音声を含める。初期表示はtestのみ。001・002・003の最終モデルと003の最良SAEに対応する。評価データの追加後は上のコマンドを再実行してWebUIを再起動する。

活性はTopK後の値が正の場合。頻度は「活性音声数／そのキャラの音声数」、平均強度は非活性の0も含めた平均、最大強度は音声間の最大値。大半のキャラは音声が1件なので、100%という表示だけから発話間の安定性を判断しない。validationはモデル選択に使用したキャラであり、testと区別して表示する。キャラ名がない資料は元のキャラIDを使い、声優では統合しない。モデルが違えば同じ特徴番号の意味も異なる。

1. SAEモデルを選ぶ。音声を使う場合は1〜120秒の音声をアップロードするか録音して「特徴を抽出」を押す。音声なしの場合は、そのままインデックスと強度を指定して「指定した特徴を追加・更新」を押すと、全特徴0から開始できる。「参照なしで開始（全特徴0）」ボタンでも開始・初期化できる。
2. 音声から抽出した場合は通常64特徴が強度順に表示される。「生成に使う強度」の列を直接編集するか、行を選択してスライダー／数値入力から「指定した特徴を追加・更新」を押す。
3. 一覧にない特徴も、インデックス（0〜16,383）と非負の強度を指定すれば追加できる。0で無効化。「開始時の値に戻す」で、音声ありなら抽出時の値、参照なしなら全特徴0に戻す。
4. 読み上げる文章を入力し、「この特徴で生成」を押す。「編集前も同じseedで生成」が有効なら、編集前後のSAEで生成した音声を並べて聴ける。

強度は倍率ではなく、SAEの活性値そのもの。編集後にTopKを適用し直さないため、追加した特徴を含め65個以上の活性も生成へ反映する。表から行を削除した場合、その特徴は0として扱う。グラフは抽出時と編集後の強度が大きい12特徴を表示する。SAEを切り替えると特徴の基底も変わるため、音声を抽出し直す。同じインデックスが異なるSAEで同じ意味になる保証はない。

参照なしの場合、指定していない特徴は0で、編集前の比較音声は全特徴0から生成する。全特徴0でもSAE decoderの学習済みバイアスを含むため、ゼロの話者トークンや無条件生成にはならない。「同じ長さで比較」はこの開始状態の予測長を使う。参照なしの設定JSONには `source: manual`、`reference_sha256: null` を記録する。

長さは次の3通りで指定できる。

- **同じ長さで比較**：編集前のSAEから予測した長さを両方に使用。初期設定。
- **特徴から自動予測**：編集前後それぞれの特徴から発話長を予測。速度に関係する変化も確認したいときに使う。
- **秒数を指定**：指定した長さで両方を生成。

「生成設定」でseed、生成ステップ数、CFG、長さの上限を調整できる。既定値はseed 42、32 step、CFG 3、上限20秒。生成したWAVと、モデルのハッシュ・参照音声のハッシュ・元と編集後の特徴・生成設定を含むJSONをダウンロードできる。

モデルは初回ロード後に再利用する。特徴はセッションごとに保持し、音声やモデルの変更時に無効化する。重いGPU処理は直列実行する。HDDの `outputs/palette_webui/tmp` に配信用ファイル、`outputs/palette_webui/outputs` に生成音声とJSONを保存する。音声や特徴はW&Bには送信しない。`--cache-root` で配置先を変更できる。

モデルを明示する場合：

```bash
UV_CACHE_DIR="$PWD/.cache/uv" uv run --no-sync python gradio_app_palette.py \
  --resampler /absolute/path/resampler/last.pt \
  --sae /absolute/path/sae/last.pt --name custom_sae \
  --server-port 7862
```

このworkspaceでは `irodori-palette-webui.service` としてバックグラウンド起動している。URL・ログ位置・起動コマンドは `data/palette/webui.json`。停止するとGPUメモリも解放される。

```bash
systemctl --user status irodori-palette-webui.service
systemctl --user stop irodori-palette-webui.service
```

検証では35件のテストに加えて、実音声を用いた64特徴抽出・強度変更・65個目の追加・編集前後の生成・完全リセット・モデル切替・セッション分離をGradio API経由で確認した。記録は `data/palette/webui_verification.json`。ブラウザ接続が利用できなかったため、画面の実クリック確認は未実施。

## このworkspaceでの準備・検証結果（2026-11-06）

- 参照音声1,200件（約2.83時間）、train 960／validation 120／test 120。今回は全キャラグループから1件ずつ取得。
- 全参照のlatent・refiner出力と、疑似教師2,400件（train 1,920／validation 240／test 240）をSSDへ保存済み。上の手順はResampler学習から開始できる。
- 全音声のハッシュ・デコード・非クリッピング・長さ・キャラ分割を検査。全キャッシュのtensor形状・有限値・作成条件の一致も確認済み。
- RTX 4070 Ti SUPER / 16 GBでResamplerとSAEを短時間学習し、保存・再開・特徴編集付き推論まで確認。さらにResamplerのバッチ8〜128とcheckpointing有無を比較。ユーザー指定でbatch 16／勾配蓄積なし／checkpointingなしを採用した。
- 試行中のPyTorch最大割り当てVRAMはResampler約2.44 GiB（batch 8・checkpointingなし・最大長バッチ）、SAE約4.37 GiB（batch 16・16,384特徴・k=64）。GPU全体の予約メモリや、あらゆる設定での上限を表す数値ではない。
- 以前の同じ256学習ペア・32更新の比較では、Resamplerの学習ループはbatch 1×蓄積8で16.77秒、batch 8×蓄積1で2.73秒だった（両方checkpointingあり）。モデル読込・評価・保存時間は含まない。旧計測記録は `data/palette/batch_probe.json`、今回の比較は上の速度表と `data/palette/batch_sweep.json`。
- ユニットテスト9件とRuffチェックが通過。詳細は `data/palette/readiness.json` と `data/palette/cache_verification.json`。

`outputs/palette_smoke/` の重み・音声は実行経路の検証用。本学習は上のバックグラウンド処理で進め、生成品質・特徴の意味は学習後に評価する。6参照だけの動作確認用SAE入力キャッシュは、Resampler学習完了後に全1,200参照から自動で作り直す。
