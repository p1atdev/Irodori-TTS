# Speaker Inversion用の複数発話データセット

設定は `configs/speaker_inversion_dataset_v1.json`。1,000〜1,200キャラ、各20〜50発話を目標に、実音声と書き起こしのペアを準備する。8トークンのSpeaker Inversionを学習し、その後512特徴・TopK 8のSAEを比較するためのデータであり、この準備コマンド自体は学習しない。

## v1の採用データ

2026-11-06に確定した音声の集計。各キャラ20〜50発話、中央値37発話。1発話の長さの中央値は約7.9秒。

| ソース | キャラ数 | 発話数 | 音声時間 |
| --- | ---: | ---: | ---: |
| eroge_v2 | 576 | 20,585 | 54.80時間 |
| アークナイツ | 232 | 5,957 | 12.22時間 |
| FGO | 230 | 10,613 | 22.76時間 |
| 原神 | 122 | 5,227 | 10.59時間 |
| 合計 | 1,160 | 42,382 | 100.37時間 |

発話分割はtrain 34,044件、validation 4,169件、test 4,169件。SAE用のキャラ分割はtrain 928人、validation 116人、test 116人。captionが付くのはアークナイツの5,957件のみで、それ以外は書き起こしを条件にする。元音声FLACの採用分は約22.49 GiB。

全42,382件のSSDキャッシュ作成と整合性検証は完了済み。実音声latentとテキスト・caption条件の合計は約5.25 GiB。キャラ別およびsplit別の学習用manifestも全体manifestとの一致を検証している。

## 保存先と再実行

- HDD: `data/speaker_inversion/dataset_v1/`。元音声から変換したFLAC、出典、メタデータ、manifest、ログ、一時ファイル。
- SSD: `/home/plat/.cache/irodori-palette/speaker_inversion_datasets/<fingerprint>/`。実音声latentと凍結モデルのテキスト・caption特徴。
- 最終の件数・時間・容量はHDDの `summary.json`、全件検証結果は `verification.json`。

リポジトリ直下から順に実行する。CUDAを利用できるホスト環境が必要なのは `cache`。通常のサンドボックスからはこの端末のGPUを利用できない。

```bash
export UV_CACHE_DIR="$PWD/.cache/uv"
uv run --no-sync python prepare_speaker_inversion_dataset.py inventory
uv run --no-sync python prepare_speaker_inversion_dataset.py plan
uv run --no-sync python prepare_speaker_inversion_dataset.py download
uv run --no-sync python prepare_speaker_inversion_dataset.py finalize
uv run --no-sync python prepare_speaker_inversion_dataset.py cache
uv run --no-sync python prepare_speaker_inversion_dataset.py verify
```

`download` は保存済みの成功例と恒久的な除外を読み飛ばし、通信失敗を再試行する。`cache` は同じデータ・モデルの完成済みファイルを再利用する。設定を変えた実験は別の `--output` に保存する。既存のResampler用 `data/palette/dataset/` と共通キャッシュのpointerは更新しない。

## キャラと音声の選定

データセットrevisionは固定。アークナイツとFGOは全メタデータ表、eroge_v2は先頭64 shard、原神は先頭32 shardを調べる。全コーパスの一様抽出ではない。音声埋め込み型Parquetは必要なrow groupだけを読み、アーカイブ全体をSSDへ保存しない。

話者は作品＋キャラで区別し、同じ声優という理由では統合しない。別衣装などの統合と汎用ラベル除外は既存の `configs/palette_characters.json` およびキャラ対応関数に従う。eroge_v2は作品を巡回して選び、特定の作品だけに偏らないようにする。

選定時には補充候補も取得する。音声をデコードし、2〜20秒、有限値、RMS、フルスケール到達を検査する。キャラ内の同じ正規化テキストと、データ全体の完全一致PCMを除外してから、キャラごとの20〜50件を確定する。ノイズ除去、無音トリミング、速度変更は行わない。再圧縮や異なる切り出しの網羅的な重複検出、全件のASR照合・試聴は実施していない。

captionは出典の値を保持する。アークナイツは日本語の場面名を使い、captionがない音声は空欄にする。感情ラベルを推測して追加しない。書き起こしはcaptionとは別の条件である。

追加の除外・別名対応は `configs/speaker_inversion_dataset_v1_curation.json` に保存する。プレイヤー名などの未展開変数を含む話者ラベル、および未解決の変数・markupが残る書き起こしは、発話内容を推測せず除外する。Cloud RetainerとXianyunは[公式告知](https://www.hoyoverse.com/en-us/news/122237)で同一キャラと確認できるため統合する。

## 2種類の分割

- `utterance_split`: 各キャラ内でtrain / validation / testを約80 / 10 / 10に分割する。validationとtestは最低2件ずつ確保する。Speaker Inversionを学習するのはそのキャラのtrain発話だけ。
- `sae_split`: キャラ単位のtrain / validation / test。1キャラの全発話で共通。SAEの辞書を学習する際はtrainキャラの埋め込みだけを使う。validation/testキャラの埋め込みも、それぞれのキャラのtrain発話から最適化してよい。

pilotで設計判断に用いたアーミヤはSAEのtrainキャラに固定する。未見作品・未見声優の分割ではない。

## 学習に渡すファイル

`training_manifest.jsonl` は全キャラを含む。各行に `speaker_id` / `character_group`、`text`、`caption`、`latent_path`、`condition_path`、`num_frames`、両方のsplitを持つ。各キャラのmanifestは `training_characters.jsonl` から参照できる。

既存 `train.py` のSpeaker Inversionは1回につき1キャラの埋め込みを学習するため、渡すのは対象キャラのmanifest。全キャラのmanifestを使う学習では、キャラIDで埋め込みを選ぶtrainerが必要になる。

複数キャラの学習には `train_speaker_inversion.py` を使用する。設定・再開・評価・キャラ別の書き出しは [学習手順](speaker_inversion_training.md) を参照。

`.pt` は既存trainerで読み込めるFP32の `(T, 32)` 実音声latent。`.safetensors` はテキスト・caption特徴、token IDs、mask、発話長などを含む。captionがない場合は `has_caption=false`、`caption_mask=false` とし、バッチを作る際にもこのmaskを保持する。話者の参照エンコーダ特徴は保存しない。

VAEの前処理は公式経路と同じ音量正規化（-16 dB設定）。各発話を個別に反射paddingし、padding後の長さが等しい音声だけをまとめてencodeする。codecのTF32畳み込みを無効にして、バッチサイズによる誤差を抑える。44発話の検証では通常の `encode_file` との最大絶対差が約1.8e-5だった。

`cache.json` が `complete=true` であり、`verification.json` が `verified=true` のものを学習に使用する。モデル・codec・音声・各キャッシュのhashと、分割・重複・tensorの有限値を記録・検証する。
