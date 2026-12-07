"""Bidirectional character / neuron browsing, using cached held-out activations."""

from .palette_explorer import SOURCES
from .palette_explorer_plots import activation_plots
from .palette_ui import feature_index


def display_rows(rows):
    return [
        [round(value, 4) if isinstance(value, float) else value for value in row] for row in rows
    ]


def build_explorer(store, protect):
    import gradio as gr

    if not store.models:
        gr.Markdown("探索用の評価データはまだありません。")
        return
    names = list(store.models)

    def character_view(name, split, source, order, character):
        data = store.get(name)
        if not character:
            return (
                "この範囲にキャラがありません。データ範囲か出典を変更してください。",
                [],
                gr.update(choices=[], value=None),
                None,
                "",
                [],
            )
        table, clips = data.character(character, split, source, order)
        audio, transcript, clip_features = data.clip(
            clips[0]["sample_id"], character, split, source
        )
        options = [
            (f"{i + 1}. {row['kind']} · {row['seconds']:.1f}秒", row["sample_id"])
            for i, row in enumerate(clips)
        ]
        return (
            f"**{len(clips)}音声**で観測 · 一度以上活性化した特徴 **{len(table)}個**",
            display_rows(table),
            gr.update(choices=options, value=clips[0]["sample_id"]),
            audio,
            transcript,
            display_rows(clip_features),
        )

    def neuron_view(name, split, source, order, index):
        data = store.get(name)
        index = feature_index(index, data.count)
        table, results = data.neuron(index, split, source, order)
        _, scope_rows, _, _ = data.scope(split, source)
        if not results:
            summary = f"**#{index}** は、この範囲では活性化していません。別の特徴番号かデータ範囲を選んでください。"
        else:
            hits = sum(r["hits"] for r in results)
            summary = f"**#{index}** · **{len(results)}キャラ**で活性化 · **{hits}/{len(scope_rows)}音声**"
        return summary, display_rows(table)

    def scope_view(name, split, source, order):
        data = store.get(name)
        keys, rows, hits, frequent = data.scope(split, source)
        # Do not read dependent dropdown values: their choices may already have
        # changed by the time a queued scope update is processed by Gradio.
        character = keys[0] if keys else None
        # A model or scope change starts from a feature observed in this scope.
        index = frequent[0] if frequent else 0
        multi = sum(len(data.groups[key]) >= 2 for key in keys)
        overview = f"**{len(keys)}キャラ · {len(rows)}音声**　／　観測された特徴 **{int((hits > 0).sum()):,} / {data.count:,}**　／　2音声以上あるキャラ **{multi}**"
        return (
            overview,
            gr.update(choices=[(data.labels[key], key) for key in keys], value=character),
            gr.update(
                choices=[(f"#{i} · {int(hits[i])}音声", i) for i in frequent],
                value=index if frequent else None,
            ),
            gr.update(value=index, maximum=data.count - 1),
            *character_view(name, split, source, order, character),
            *neuron_view(name, split, source, order, index),
            *activation_plots(data.activation_statistics(split, source)),
        )

    initial = scope_view(names[-1], "test", "all", "mean")
    gr.Markdown(
        "## 未学習キャラの特徴を探索\nキャラから特徴へ、特徴からキャラへ。表の行を選ぶと、もう一方の一覧も切り替わります。"
    )
    with gr.Row():
        model = gr.Dropdown(
            names,
            value=names[-1],
            label="探索するSAEモデル",
            interactive=True,
            filterable=False,
            min_width=220,
        )
        split = gr.Dropdown(
            [
                ("test · 最終評価", "test"),
                ("validation · 検証", "validation"),
                ("test + validation", "all"),
            ],
            value="test",
            label="データ範囲",
            interactive=True,
            elem_id="explorer-split",
            filterable=False,
            min_width=220,
        )
        source = gr.Dropdown(
            [("すべて", "all"), *[(v, k) for k, v in SOURCES.items()]],
            value="all",
            label="出典",
            interactive=True,
            filterable=False,
            min_width=220,
        )
        order = gr.Dropdown(
            [("平均強度", "mean"), ("活性頻度", "frequency"), ("最大強度", "maximum")],
            value="mean",
            label="ランキングの並び順",
            interactive=True,
            filterable=False,
            min_width=220,
        )
    overview = gr.Markdown(initial[0], elem_id="explorer-overview")
    gr.Markdown(
        "多くのキャラは**1〜2音声**です。**1/1の100%は、1回の観測**を表します。平均強度には非活性の0も含めます。モデルを変えると、同じ番号でも別の特徴です。"
    )
    with gr.Accordion("発火頻度の統計・グラフ", open=True):
        gr.Markdown(
            "選択中のモデル・データ範囲・出典で集計します。**1音声で特徴の値が正なら1回**と数え、発火率の分母は対象音声数です。キャラではなく音声を同じ重みで数えます。"
        )
        statistics = gr.Markdown(initial[12], elem_id="explorer-activation-statistics")
        with gr.Row():
            ranking_plot = gr.Plot(
                initial[13],
                label="発火回数 上位20インデックス",
                min_width=420,
                elem_id="explorer-activation-ranking",
            )
            distribution_plot = gr.Plot(
                initial[14],
                label="発火回数の分布（全特徴）",
                min_width=420,
                elem_id="explorer-activation-distribution",
            )
        index_plot = gr.Plot(
            initial[15], label="全インデックスの発火回数", elem_id="explorer-activation-indices"
        )
        gr.Markdown(
            "グラフにカーソルを合わせると回数・割合を確認できます。ドラッグで拡大、ダブルクリックで戻ります。"
            "分布の縦軸は対数です。**この範囲で未発火でも、学習全体で死んだニューロンとは限りません。**"
        )
    with gr.Row():
        with gr.Column(min_width=420):
            gr.Markdown("### キャラ → よく活性化する特徴")
            character = gr.Dropdown(
                choices=initial[1]["choices"],
                value=initial[1]["value"],
                label="キャラを検索・選択",
                interactive=True,
            )
            character_summary = gr.Markdown(initial[4], elem_id="explorer-character-summary")
            character_table = gr.Dataframe(
                value=initial[5],
                headers=["特徴番号", "活性回数/音声数", "頻度 (%)", "平均強度", "最大強度"],
                datatype=["number", "str", "number", "number", "number"],
                type="array",
                interactive=False,
                label="特徴の行を選ぶと、その特徴が活性化するキャラを表示",
                max_height=420,
                show_search="none",
                elem_id="explorer-character-features",
                wrap=True,
                column_widths=[70, 100, 70, 100, 100],
            )
        with gr.Column(min_width=420):
            gr.Markdown("### 特徴 → よく活性化するキャラ")
            frequent = gr.Dropdown(
                choices=initial[2]["choices"],
                value=initial[2]["value"],
                label="活性音声数の多い特徴（上位100）",
                interactive=True,
            )
            with gr.Row():
                index = gr.Number(
                    value=initial[3]["value"],
                    maximum=initial[3]["maximum"],
                    minimum=0,
                    precision=0,
                    label="調べる特徴番号",
                )
                inspect = gr.Button("この特徴を調べる", variant="primary")
            neuron_summary = gr.Markdown(initial[10], elem_id="explorer-neuron-summary")
            neuron_table = gr.Dataframe(
                value=initial[11],
                headers=["キャラ", "活性回数/音声数", "頻度 (%)", "平均強度", "最大強度"],
                datatype=["str", "str", "number", "number", "number"],
                type="array",
                interactive=False,
                label="キャラの行を選ぶと、そのキャラの特徴と音声を表示",
                max_height=420,
                show_search="none",
                elem_id="explorer-neuron-characters",
                wrap=True,
                column_widths=[220, 100, 75, 90, 90],
            )
    gr.Markdown("### 選択したキャラの音声")
    with gr.Row():
        with gr.Column(min_width=320, scale=3):
            clip = gr.Dropdown(
                choices=initial[6]["choices"],
                value=initial[6]["value"],
                label="試聴する音声",
                interactive=True,
            )
            audio = gr.Audio(
                value=initial[7], label="評価に使った参照音声", type="filepath", interactive=False
            )
            transcript = gr.Textbox(
                value=initial[8], label="書き起こし", interactive=False, lines=3
            )
        with gr.Column(min_width=320, scale=2):
            clip_table = gr.Dataframe(
                value=initial[9],
                headers=["特徴番号", "この音声での強度"],
                datatype=["number", "number"],
                type="array",
                interactive=False,
                max_height=300,
                label="この音声の活性（行を選択して探索）",
                show_search="none",
                elem_id="explorer-clip-features",
            )
    with gr.Accordion("集計について", open=False):
        gr.Markdown(
            "活性はSAEのTopK後の値が0より大きい場合です。キャラごとに音声全件を使い、頻度・平均・最大を集計しています。ランキングには一度以上活性化したものを表示します。\n\n学習キャラは全て除外しています。testは学習とモデル選択に使っていないキャラ、validationは学習に使わずモデル選択に使ったキャラです。キャラ名がない出典は元のキャラIDで表示し、声優名では統合しません。"
        )

    character_outputs = [character_summary, character_table, clip, audio, transcript, clip_table]
    neuron_outputs = [neuron_summary, neuron_table]
    scope_inputs = [model, split, source, order, character, index]
    scope_outputs = [
        overview,
        character,
        frequent,
        index,
        *character_outputs,
        *neuron_outputs,
        statistics,
        ranking_plot,
        distribution_plot,
        index_plot,
    ]
    for component in (model, split, source):
        component.input(
            protect(scope_view),
            inputs=[model, split, source, order],
            outputs=scope_outputs,
            api_name="explorer_scope" if component is model else False,
            concurrency_id="palette_explorer",
        )
    character.input(
        protect(character_view),
        inputs=[model, split, source, order, character],
        outputs=character_outputs,
        api_name="explorer_character",
        concurrency_id="palette_explorer",
    )
    for component, event in ((inspect, "click"), (index, "submit")):
        getattr(component, event)(
            protect(neuron_view),
            inputs=[model, split, source, order, index],
            outputs=neuron_outputs,
            api_name="explorer_neuron" if component is inspect else False,
            concurrency_id="palette_explorer",
        )

    def sort_views(name, split, source, order, character, index):
        return (
            *character_view(name, split, source, order, character),
            *neuron_view(name, split, source, order, index),
        )

    order.input(
        protect(sort_views),
        inputs=scope_inputs,
        outputs=[*character_outputs, *neuron_outputs],
        api_visibility="private",
        concurrency_id="palette_explorer",
    )

    def choose_feature(name, split, source, order, value):
        if value is None:
            raise ValueError("特徴番号を指定してください。")
        index = feature_index(value, store.get(name).count)
        return index, *neuron_view(name, split, source, order, index)

    frequent.input(
        protect(choose_feature),
        inputs=[model, split, source, order, frequent],
        outputs=[index, *neuron_outputs],
        api_visibility="private",
        concurrency_id="palette_explorer",
    )

    def selected_feature(name, split, source, order, evt: gr.SelectData):
        if not evt.row_value:
            raise ValueError("特徴の行を選び直してください。")
        return choose_feature(name, split, source, order, evt.row_value[0])

    for table in (character_table, clip_table):
        table.select(
            protect(selected_feature),
            inputs=[model, split, source, order],
            outputs=[index, *neuron_outputs],
            api_visibility="private",
            concurrency_id="palette_explorer",
        )

    def selected_character(name, split, source, order, evt: gr.SelectData):
        if not evt.row_value:
            raise ValueError("キャラの行を選び直してください。")
        key = store.get(name).by_label.get(evt.row_value[0])
        if key is None:
            raise ValueError("表示範囲を変更したため、キャラを選び直してください。")
        return key, *character_view(name, split, source, order, key)

    neuron_table.select(
        protect(selected_character),
        inputs=[model, split, source, order],
        outputs=[character, *character_outputs],
        api_visibility="private",
        concurrency_id="palette_explorer",
    )

    def play_clip(name, split, source, character, sample_id):
        path, transcript, features = store.get(name).clip(sample_id, character, split, source)
        return path, transcript, display_rows(features)

    clip.input(
        protect(play_clip),
        inputs=[model, split, source, character, clip],
        outputs=[audio, transcript, clip_table],
        api_name="explorer_audio",
        concurrency_id="palette_explorer",
    )
