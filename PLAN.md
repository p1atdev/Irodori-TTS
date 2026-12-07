# Irodori-TTS Palette

https://github.com/Aratako/Irodori-TTS の機能拡張。

Sparse Autoencoder を利用した声質の制御を目的とする。

## 方法

4.1 smallでは、入力情報によって声を制御する手法は3種類あり、

- caption
- reference audio
- speaker inversion

が存在する。

ここでは、reference audio を経由して声を参照する機能を利用してSAEを学習する。

具体的には reference audio は以下のような経路を通る

- reference audio (wav) → VAE (latent) → refiner (transformer xN) → speaker_norm → 先頭平均トークン追加 → denoiser

参照音声トークン数は音声長に依存する。可変長でもtoken単位のSAEは構成できるが、今回は音声全体を一組の編集可能な特徴として表現したいため、以下の設計にする。

- reference audio (wav) → VAE → refiner → speaker_norm・平均トークン追加 → {resampler → [SAE] →} denoiser

Perceiver Resampler を通すことでトークン数を固定し、そのあとにSAEを差し込んで学習を行う。
初期設定は8トークン・768次元・2層。SAEを学習する前にResamplerだけをキャリブレーションし、後に16トークンなどと比較する。
先頭トークンはduration予測が使うため、元の平均トークンに残差を加える形で、その役割を保つ。

元モデルの音声参照生成で事前に最終latent `x0` を作り、生成wavや途中の軌跡は保存しない。
学習時にnoiseとtを引いて `x_t=(1-t)*x0+t*noise` を作り、同じx_t・t・テキストに対する元参照特徴／Resampler出力のvelocity予測を一致させる。
教師と生徒は同じ凍結DiTを共有し、教師のみno_grad。生徒は凍結DiTを通じてResamplerまで勾配を返す。
これは `noise-x0` を正解にする通常のflow matching lossとは区別し、durationと先頭トークンのMSEも補助損失にする。

その後は、denoiserを取り外し、以下のように SAE を学習する

- latent → refiner (transformer xN) → resampler (M tokens) → SAE encode → SAE decode ← M tokens とMSE
  - 補助的に duration 予測ともロスを取る

SAE入力は学習済みResamplerで事前計算する。初期設定は8×768をflattenし、16,384特徴・非負TopK（k=64）。先頭トークンもSAEに含める。
SAE学習ではDiTをGPUに載せず、duration補助損失には小さい予測ヘッドだけを使う。
両段階のoptimizerは `schedulefree.RAdamScheduleFree` とし、外部scheduler・warmupは付けない。
Resamplerはbf16・バッチ16・勾配蓄積なし・activation checkpointingなしで20,000 step学習する。RTX 4070 Ti SUPERでバッチ8〜128を計測し、8〜16がほぼ同速だった結果を踏まえ、ユーザー指定で16を採用した。SAEはバッチ16・5,000 stepとする。両段階をW&Bの `irodori-palette` projectへ記録する。
評価とcheckpoint保存前にoptimizerもevalへ切り替え、SAEのdecoder基底はforward内で正規化する。

SAEが常に完全な再構成をできるとは限らないため、初期検証後にSAEを含めた追加キャリブレーションも検討する。この追加段階は未実装。

実装・実行手順は [docs/palette.md](docs/palette.md) を参照。

## データセット

日本語の音声に限定する。

2026-11-06 時点のユーザーによる小規模サンプルの試聴結果を反映し、
音質が良好だったゲーム・演技音声の以下5系統を候補とする。
初回の小規模検証では eroge_v2 を主軸に、Arknights・FGO・Genshin を同数ずつ加える4系統構成とする。
OOPPEENN は eroge_v2 の代替候補として保持し、初回は両方を混ぜない。
従来の「Emiliaを主軸にする」案は取り下げる。

- 試聴で品質が良好だった候補
  - https://huggingface.co/datasets/OOPPEENN/56697375616C4E6F76656C5F44617461736574: 試聴では音質・書き起こしが良好で、多様性も期待できた。今回のサンプルは小さい4作品から取得したため、拡大時には別作品も確認する。
  - https://huggingface.co/datasets/NandemoGHS/Japanese-Eroge-Voice-V2 : 試聴ではノイズが少なく、書き起こしも良好。一部に作品・シーン・キャラクターIDがあり、欠損もある。
  - https://huggingface.co/datasets/deepghs/arknights_voices_jp : 試聴では音質が良く、長い文章や発話の多様性もあった。キャラクターIDと声優情報を持つ。
  - https://huggingface.co/datasets/deepghs/fgo_voices_jp : 試聴では音質・書き起こしが良好で、多様性も期待できた。キャラクターIDと声優情報を持つ。
  - https://huggingface.co/datasets/OpenSpeechHub/Genshin-Voice-Ja : 試聴では音質・書き起こしが良好で、多様性も期待できた。キャラクター・役名のラベルを持つ。
- 初回学習から外す候補（必要になれば少量の補助データとして再検討）
  - https://huggingface.co/datasets/amphion/Emilia-Dataset: 試聴では複数人の発話、ノイズ、書き起こしの誤り、末尾の途切れが見られた。日常会話中心の発話も今回の主な用途とは合いにくかった。
  - https://huggingface.co/datasets/espnet/yodas3: 試聴ではEmiliaよりノイズは少なかったが、BGM・雑音、書き起こしの誤り、合成音声と思われる発話が多かった。
  - https://huggingface.co/datasets/reazon-research/reazonspeech: 試聴ではテレビ番組らしい音声で、ノイズや余計な音が多かった。
- 未試聴の追加候補
  - https://huggingface.co/datasets/NandemoGHS/Japanese-Eroge-Voice
  - https://huggingface.co/datasets/deepghs/girlsfrontline_voices_jp : 話者ラベルあり、書き起こしあり
  - https://huggingface.co/datasets/ultemica/honkai-star-rail-voices : 話者ラベルあり、書き起こしあり
  - https://huggingface.co/datasets/ultemica/wuthering-waves-voices : 話者ラベルあり、書き起こしあり
  - https://mozilladatacollective.com/datasets/cmu5xbhnf00fmnq07z9p3aa70
  - 必要に応じて購入済みDLSiteの音声を追加可能
- 検証用
  - あみたろ: https://amitaro.net/
  - ずんだもん: https://zunko.jp/multimodal_dev/twitter_account_dashboard.php

- 必要であればアノテーション用のモデル
  - https://huggingface.co/third-intelligence/Haas-ja-v1.0: 軽量で高精度な書き起こしモデル

### 初回の小規模検証用データ

ユーザーの方針に合わせ、OOPPEENN と eroge_v2 は片方だけを採用する。
まずは作品・キャラクターIDを使って Parquet から選別できる eroge_v2 を採用する案とする。
これは取得・選別方法による選択であり、試聴で両者の品質に優劣がついたためではない。
OOPPEENN と eroge_v2 の相互重複調査は、将来両方を併用する場合に行う。

初回は20,000件を目指さず、以下の1,200参照クリップを目安にする。
配分はクリップ数ベースで主軸50%、残り3系統を均等とする。

| データセット | 目標クリップ数 | 各キャラ2件なら必要なキャラ数 |
| --- | ---: | ---: |
| eroge_v2 | 600 | 300 |
| Arknights | 200 | 100 |
| FGO | 200 | 100 |
| Genshin | 200 | 100 |
| 合計 | 1,200 | 600 |

- 2026-11-06 に上記配分で1,200件を準備済み。異なるキャラを優先した結果、今回は管理用キャラグループ1,200種類から各1件となった。合計約2.83時間、train 960件・validation 120件・test 120件。
- 1キャラクターにつき最大2件。まず異なるキャラから1件ずつ選び、その後に2件目を選ぶ。1件しか適格音声がないキャラも利用し、2件に水増ししない。
- 目標に足りなくても同じキャラを3件以上に増やして埋めない。必要ならゲーム3系統を共通して確保できる件数まで下げ、eroge_v2 をその3倍にすることで50%・均等配分を保つ。
- eroge_v2 内では作品を順番に巡回し、各作品から異なるキャラを選ぶ。まず作品の広がりを確保し、同一作品に偏らせない。
- 2件選べる場合は、重複した台詞を避け、通常の発話と表情のある発話など、話し方・長さが異なる組み合わせを優先する。感情ラベルがなければ無理に付与せず、異なる台詞を選んで試聴する。
- 音声長は既存プレビューと同じ2〜20秒を暫定範囲とし、単独話者の発話で、BGM・強いノイズ・途中切れが目立たないものを選ぶ。
- 2件上限は声の種類を広く集めるための初期設定。速度・感情などの特徴も探索するが、この件数だけで十分に分離できるとは前提にしない。結果を見て、話し方の異なる発話を追加する。

### 話者識別と選別・分割

- 声の識別は作品・キャラクター単位とする。同じ声優が演じる別キャラクターを統合しない。声優名は補足メタデータとして保持する。
- データセットごとのラベルを名前空間付きで保持する。eroge_v2 は `source_dataset + char_id`、各ゲームはゲーム名＋キャラクターIDを基本にし、同じ作品・キャラクターの対応が確認できた場合に限りラベル間で対応づける。
- キャラクターID欠損や複数話者をまとめたラベルは初回の対象から外す。既存の eroge_v2 プレビュー100件では14件がID欠損だった。Genshin の汎用的な役名などは、異なる人物をまとめたラベルでないか確認する。
- 衣装・別バージョンなどで同じキャラクターに複数IDがある場合は、確認できたものを同じグループにし、2件上限とデータ分割に反映する。声優が同じという理由だけでは統合しない。
- 音声の完全重複・同じ元録音の別クリップは選別時に除外する。ハッシュ一致だけでは検出できない再圧縮や切り出し違いについても、元録音IDなど利用可能な情報を使う。
- 学習・検証・テストはキャラクター単位で80%・10%・10%を目安に分割し、同じキャラの最大2件を別のsplitに分けない。各データセット内で分割して構成比を保つ。全キャラ2件なら、合計960・120・120クリップとなる。
- 主な評価対象は未見キャラクターへの汎化。作品単位の分割は初回の必須条件にはせず、同じ声優の別キャラも別splitに入り得るため、未見作品・未見声優の評価とは区別する。
- 書き起こしは発話内容のテキストであり、声質・感情を記述するcaptionとは区別する。参照音声用の書き起こしは必須条件にしない。
- 試聴音声と出典メタデータは `data/palette_preview/`、ユーザーの試聴所見は `data/palette_preview/review_feedback.json` に保存している。
- 学習用の選別済みmanifest・候補音声は `data/palette/dataset/`、学習時の音声・latent・特徴キャッシュはSSD上の `/home/plat/.cache/irodori-palette` に配置する。保存先は環境変数 `IRODORI_PALETTE_CACHE` または `--cache-root` で変更可能。


今回の学習で特徴的なのは、生成側の正解音声が必要ないという点。
同一話者のラベルがない場合でも、参照音声を入力しつつ、他の音声の書き起こしを生成条件として利用することができ、ロスを取る対象は元のモデルの知識なので、自己知識蒸留みたいな感じになる。

ゲーム音声の場合は話者ラベルがついていて、明示的にGTが与えられるので、必要に応じて最終的な品質の改善に利用できるかもしれない。

今回は同一話者の再現というよりも多様な声のスタイルをSAEが見る必要があるので、話者ラベルがついているデータが大量にあったとしても、バランスの調整が必要かもしれない。


