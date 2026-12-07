# キャラ別Speaker Inversionの学習

`train_speaker_inversion.py` は、準備済みの実音声latent・書き起こし・caption条件から、キャラごとの8×768埋め込みだけを学習する。TTS本体を凍結し、参照音声、参照エンコーダ、Resamplerは使用しない。

## 学習設定

設定ファイルは `configs/speaker_inversion_bank_v1.json`。

| 項目 | 初期設定 |
| --- | --- |
| 埋め込み | 各キャラ8×768、FP32 |
| 初期化 | 全キャラ共通の初期値。8つのトークンスロットは異なる乱数で初期化 |
| Optimizer | AdamW、学習率0.01、weight decay 0、一定学習率 |
| バッチ | 4キャラ×各2発話＝8発話 |
| 学習量 | 各キャラ500更新＝各1,000回の発話提示 |
| 損失 | 実音声に対するflow matching＋0.1×duration Huber |
| 検証 | 学習前、各キャラ100更新ごと、最終更新 |
| チェックポイント | 全体1,000ステップごと、正常終了時 |
| 再現性 | deterministic演算を有効化、SDPAを使用 |

1,160キャラの場合、全体では145,000ステップになる。`updates_per_character` は全体のステップ数ではない。pilotは1キャラ×8発話×500更新だったため、初期設定の発話提示回数はpilotの4分の1。増やす場合は `updates_per_character` または `utterances_per_character` を調整する。

キャラを巡回する順序と、各キャラの学習発話の順序をシャッフルする。発話数の多いキャラだけが頻繁に更新されることはない。各キャラを別のParameterとしてAdamに渡すことで、今回のバッチに入らないキャラの埋め込み・momentum・stepカウンタを保持する。キャラ間で勾配を共有しない。

## 実行

リポジトリ直下で実行する。CUDAを使用できるホスト環境が必要。

```bash
export UV_CACHE_DIR="$PWD/.cache/uv"

# 全キャラを学習。W&Bは標準でonline。
uv run --no-sync python train_speaker_inversion.py train

# 同じ設定・キャラ集合で、最後のチェックポイントから再開。
uv run --no-sync python train_speaker_inversion.py train --resume

# 学習終了後、validationで選んだ埋め込みをtest発話で評価。
uv run --no-sync python train_speaker_inversion.py evaluate --weights best --split test

# 初期値と比較する場合。
uv run --no-sync python train_speaker_inversion.py evaluate --weights initial --split test
```

既定のデータは `data/speaker_inversion/dataset_v1/`、出力は `outputs/speaker_inversion/005_bank_v1/`。別の試行では `--config` と `--output` を指定する。設定やデータ、キャラの対応が変わった場合の誤った再開を拒否する。

`--character` にはmanifest内の正確な `character_group` を指定する。複数回指定できる。省略時はSAEのtrain/validation/testキャラすべての埋め込みを、それぞれの**発話train splitのみ**から学習する。キャラ数を絞った試行は別の出力先に保存し、再開・評価時も同じ指定を使う。

```bash
uv run --no-sync python train_speaker_inversion.py train \
  --character arknights:arknights:amiya \
  --output outputs/speaker_inversion/amiya_bank_trial \
  --stop-after-steps 10 --wandb-mode disabled

uv run --no-sync python train_speaker_inversion.py train \
  --character arknights:arknights:amiya \
  --output outputs/speaker_inversion/amiya_bank_trial \
  --resume --wandb-mode disabled
```

`--stop-after-steps N` は全体の通算ステップNで保存して終了する。プロセスが異常終了した場合は、最後に保存したチェックポイントから再開する。Optimizer、キャラ・発話の順序、更新回数、乱数状態、validationで選択した埋め込みを保存する。途中で設定を変える用途のwarm startではない。

## 検証と保存形式

各キャラのvalidation発話を、固定ノイズと4つのtimestepで評価する。キャラごとのvalidation lossが最小の埋め込みを `best` に保存する。初期値が最良なら初期値を保持し、その場合は書き出しmanifestの `selected_update` が0になる。test発話は学習・checkpoint選択には使わず、`evaluate` コマンドで別途評価する。これらの損失は聴感上の音質スコアではない。

captionのない発話は、ゼロの特徴とfalseのmaskを保ち、duration予測にも `has_caption=false` を渡す。padding部分をflow matchingの損失から除外し、長い発話だけが重くならないよう発話ごとに平均する。

- `trainer_last.pt`: Optimizer・乱数・sampling状態を含む再開用チェックポイント。
- `best.bank.safetensors` / `last.bank.safetensors`: `(キャラ数, 8, 768)` の `embeddings`、共通初期値、更新回数。
- `characters.jsonl`: bank内のindexとキャラID、ソース、SAE用splitの対応。
- `metrics.jsonl` / `validation.jsonl`: 学習指標とキャラごとのvalidation指標。
- `training_summary.json`: 完了状態、更新数、初期値とbestのvalidation指標、所要時間・GPUメモリ。
- `evaluation_<weights>_<split>.json`: キャラごとの評価と、キャラを等重みで集計した平均。

正常に全更新を終えると `exports/best/` にキャラ別の `.speaker.safetensors` を書き出す。既存の推論コードの `--ref-embed` で使用できる `speaker_embedding` 形式。対応表は同じディレクトリの `manifest.jsonl` に保存する。`last` も必要な場合は次を実行する。

```bash
uv run --no-sync python train_speaker_inversion.py export --weights last
```

SAEに渡すリストは `exports/best/sae_train.jsonl`、`sae_validation.jsonl`、`sae_test.jsonl`。1キャラの8トークン全体を1サンプルとして扱い、辞書の学習にはtrainキャラだけを使う。512特徴・TopK 8の設定をconfigに記録しているが、このコマンドが学習するのはSpeaker Inversionまで。

学習キャッシュは既存のSSDを利用し、ホストRAMのtensor cacheは最大512 MiB。出力・一時ファイルはHDDに置く。VRAMが足りない場合は、別configでバッチを小さくするか `gradient_checkpointing` を有効にする。

## 動作確認

W&Bの横軸は `step`（全体のoptimizer更新回数）を使う。`_step` はW&B内部のログ行番号であり、再開や初期評価の追記では学習ステップと一致しない。`initial_validation_macro/*` は学習前の全キャラ平均をstep 0に、`best_validation_macro/*` は全キャラが同じ評価回数に到達した時点の選択済みcheckpointの平均を記録する。`validation/*` はそのバッチで評価したキャラの平均。これらはsummaryとhistoryで同じキー名を使う。

修正前の完了済みrunは `uv run --no-sync python repair_speaker_inversion_wandb.py --output <出力ディレクトリ>` で修復できる。既存の学習履歴を保持し、保存済み評価から不足していた履歴を追記する。W&B側に残る旧summaryキーは値をnullにし、自動グラフから非表示にする。修正前のsummaryと修復記録は出力ディレクトリに保存する。

CPUテストでは、未使用キャラのAdam状態の保持、キャラ均等sampling、保存・再開、caption欠損とpadding、キャッシュ破損検知を確認した。実データでは4ソースから1キャラずつ、各3更新のGPU学習を実行し、中断・再開と連続実行で埋め込み・Optimizer・sampler・best選択が完全一致することを確認した。同じGPU・ソフトウェア環境での確認であり、別環境間のbit単位の一致を保証するものではない。

検証結果は `outputs/speaker_inversion/bank_code_smoke_20261106/verification.json`。既存の推論用loaderで全4キャラの書き出しを読み込み、test発話での評価まで実行済み。この動作確認は収束・音質評価を目的とした本学習ではない。
