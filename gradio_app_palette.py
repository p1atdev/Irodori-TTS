"""Inspect and edit trained SAE features, then synthesize speech in a local WebUI."""

import argparse
import functools
import logging
import os
import tempfile
from pathlib import Path

import numpy as np

from irodori_tts.palette_io import configure_cache
from irodori_tts.palette_ui import (
    ModelChoice,
    PaletteRuntime,
    discover_models,
    edited_features,
    feature_index,
    original_rows,
    set_feature,
)

CSS = """
.gradio-container {width: 100% !important; min-width: 0 !important; max-width: 1440px !important; margin: auto;}
.gradio-container .main, .gradio-container .tabs, .gradio-container .tabitem {min-width: 0; max-width: 100%;}
#palette-header {padding: 10px 0 8px;}
#palette-header h1 {letter-spacing: -.03em; font-size: 30px;}
#feature-summary {padding: 12px 16px; border-radius: 10px; background: var(--background-fill-secondary);}
.feature-chart {padding: 10px 14px; border: 1px solid var(--border-color-primary); border-radius: 10px;}
.feature-chart h3 {font-size: 14px; margin: 0 0 8px;}
.feature-chart .legend {font-size: 12px; margin: 0 0 12px; color: var(--body-text-color-subdued);}
.feature-line {display: grid; grid-template-columns: 55px 1fr 65px; gap: 10px; align-items: center; margin: 7px 0; font-variant-numeric: tabular-nums; font-size: 12px;}
.feature-track {display: flex; flex-direction: column; gap: 3px;}
.feature-bar {height: 5px; border-radius: 2px; min-width: 0;}
.feature-bar.original {background: #94a3b8;}
.feature-bar.edited {background: #3b82f6;}
.signed-track {position: relative; height: 5px; background: linear-gradient(to right, transparent 49.6%, #94a3b8 49.6%, #94a3b8 50.4%, transparent 50.4%);}
.signed-track .feature-bar {position: absolute;}
.feature-line .value {text-align: right;}
"""


def feature_view(snapshot, rows):
    if snapshot is None:
        return "開始方法を選ぶと、ここに活性特徴が表示されます。", ""
    values = edited_features(snapshot, rows)
    original = snapshot["features"]
    active = int((values > 0).sum())
    changed = int((values != original).sum())
    added = int(((values > 0) & (original == 0)).sum())
    if snapshot.get("source") == "character":
        source = snapshot["character"]
    elif snapshot.get("source") == "random":
        source = (
            f"{snapshot['character']} · {np.count_nonzero(original)}個抽選"
            if "character" in snapshot
            else "発火頻度から抽選"
        )
    elif snapshot.get("source") == "manual":
        source = "参照なし・直接指定"
    else:
        source = f"参照 {snapshot['reference_seconds']:.1f}秒"
    summary = (
        f"**活性 {active:,} / {len(values):,}**　·　変更 {changed}　·　追加 {added}　·　{source}"
    )
    signed = snapshot.get("signed", False)
    if signed:
        summary = f"**正 {active} ／ 負 {int((values < 0).sum())} ／ ゼロ {int((values == 0).sum())}**　·　変更 {changed}　·　{source}"
    magnitudes = np.maximum(np.abs(original), np.abs(values))
    ranked = np.argsort(-magnitudes, kind="stable")[:12]
    maximum = max(float(magnitudes.max()), 1e-6)

    def bar(value, style):
        if signed:
            width = 50 * abs(float(value)) / maximum
            left = 50 - width if value < 0 else 50
            return f'<div class="signed-track"><div class="feature-bar {style}" style="left:{left:.3f}%;width:{width:.3f}%"></div></div>'
        return f'<div class="feature-bar {style}" style="width:{100 * float(value) / maximum:.3f}%"></div>'

    bars = []
    for index in ranked:
        if magnitudes[index] == 0:
            continue
        bars.append(
            f'<div class="feature-line"><span>#{index}</span><div class="feature-track">'
            + bar(original[index], "original")
            + bar(values[index], "edited")
            + f'</div><span class="value">{float(values[index]):.3f}</span></div>'
        )
    title = "絶対値の大きい12ユニット" if signed else "強度の大きい12特徴"
    chart = (
        f'<div class="feature-chart"><h3>{title}</h3><p class="legend">灰：開始時　／　青：編集後　・　右端は編集後の値</p>'
        + "".join(bars)
        + "</div>"
    )
    return summary, chart


def user_errors(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        import gradio as gr

        try:
            return function(*args, **kwargs)
        except (ValueError, OSError) as exc:
            raise gr.Error(str(exc)) from exc
        except Exception as exc:
            logging.exception("Palette WebUI request failed")
            raise gr.Error(f"処理に失敗しました：{exc}") from exc

    return wrapped


def build_ui(runtime: PaletteRuntime):
    import gradio as gr

    choices = list(runtime.choices)
    if not choices:
        raise ValueError(
            "学習済みモデルが見つかりません。--resampler と --sae を指定してください。"
        )

    initial = runtime.choices[choices[-1]]

    def index_control(name, value=0, count=None):
        count = count or runtime.choices[name].feature_count
        return gr.Number(value=value, maximum=count - 1 if count else None)

    def strength_control(name, value):
        return gr.Number(value=value, minimum=None if runtime.choices[name].signed else 0)

    def slider_control(name, value, original=0):
        if runtime.choices[name].signed:
            span = max(1, 1.5 * max(abs(value), abs(original)))
            return gr.Slider(value=value, minimum=-span, maximum=span, step=0.01)
        return gr.Slider(
            value=value, minimum=0, maximum=max(10, 3 * value, 3 * original), step=0.01
        )

    def character_hint(choice):
        if choice.signed:
            return "キャラを選ぶと128ユニットの強度を読み込みます。負の値も編集できます。"
        return "キャラを選ぶとSAEの特徴を読み込みます。"

    def draw_count_control(choice):
        return gr.Number(
            label="抽選する特徴数",
            info="学習キャラで絶対値が上位に入った頻度から抽選します。未選択時は基準キャラも抽選します。"
            if choice.signed
            else None,
            value=choice.sample_k,
            minimum=1,
            maximum=choice.sample_max,
            step=1,
            interactive=True,
            visible=choice.sample_k is not None,
        )

    with gr.Blocks(title="Irodori Palette · Voice Editor", analytics_enabled=False) as demo:
        snapshot = gr.State(None, time_to_live=3600)
        gr.Markdown(
            "# Irodori Palette",
            elem_id="palette-header",
        )
        with gr.Tabs():
            with gr.Tab("音声を生成", id="editor"):
                with gr.Row():
                    with gr.Column(scale=4, min_width=320):
                        gr.Markdown("### 1. 開始方法")
                        model = gr.Dropdown(
                            label="音声モデル",
                            choices=choices,
                            value=initial.name,
                            interactive=True,
                        )
                        character = gr.Dropdown(
                            label="キャラクター",
                            choices=list(initial.characters),
                            value=None,
                            info=character_hint(initial),
                            interactive=True,
                            visible=initial.resampler is None,
                        )
                        draw_count = draw_count_control(initial)
                        draw = gr.Button("特徴をランダム抽選", visible=initial.sample_k is not None)
                        reference = gr.Audio(
                            label="参照音声（任意）",
                            sources=["upload", "microphone"],
                            type="filepath",
                            visible=initial.resampler is not None,
                        )
                        extract = gr.Button(
                            "特徴を抽出", variant="primary", visible=initial.resampler is not None
                        )
                        manual = gr.Button("参照なしで開始（全特徴0）", visible=not initial.signed)
                        chart = gr.HTML()
                    with gr.Column(scale=7, min_width=500):
                        gr.Markdown("### 2. 特徴を編集")
                        summary = gr.Markdown(feature_view(None, [])[0], elem_id="feature-summary")
                        gr.Markdown(
                            "「生成に使う強度」を直接編集できます。**0で無効化**。行を選ぶと下のスライダーでも調整できます。"
                        )
                        table = gr.Dataframe(
                            value=[],
                            headers=["特徴インデックス", "開始時の強度", "生成に使う強度"],
                            datatype=["number", "number", "number"],
                            type="array",
                            interactive=True,
                            static_columns=[0, 1],
                            row_count=0,
                            column_count=3,
                            max_height=350,
                            label="特徴一覧",
                            show_search="none",
                        )
                        with gr.Row():
                            index = gr.Number(
                                label="特徴インデックス",
                                value=0,
                                precision=0,
                                minimum=0,
                                maximum=(
                                    runtime.choices[choices[-1]].feature_count - 1
                                    if runtime.choices[choices[-1]].feature_count
                                    else None
                                ),
                            )
                            strength = gr.Number(
                                label="設定する強度", value=0, minimum=None if initial.signed else 0
                            )
                        slider = gr.Slider(
                            -1 if initial.signed else 0,
                            1 if initial.signed else 10,
                            value=0,
                            step=0.01,
                            label="強度を調整",
                            info="調整したら「追加・更新」を押してください。",
                        )
                        with gr.Row():
                            apply = gr.Button("指定した特徴を追加・更新", variant="secondary")
                            reset = gr.Button("開始時の値に戻す")
                        gr.Markdown("表の「生成に使う強度」をそのまま生成に使います。")
                gr.Markdown("### 3. 音声を生成")
                text = gr.Textbox(
                    label="読み上げる文章",
                    value="今日は少し早く着いたので、ここで待っていました。準備ができたら、一緒に出かけましょう。",
                    lines=3,
                )
                with gr.Row():
                    duration_mode = gr.Radio(
                        ["同じ長さで比較", "特徴から自動予測", "秒数を指定"],
                        value="同じ長さで比較",
                        label="長さの決め方",
                        scale=3,
                    )
                    seconds = gr.Number(
                        value=6, label="指定する秒数", minimum=2, maximum=60, visible=False, scale=1
                    )
                    compare = gr.Checkbox(value=True, label="編集前も同じseedで生成", scale=2)
                gr.Markdown(
                    "「同じ長さで比較」は編集前の予測長を使います。話す速度の変化も試すときは「特徴から自動予測」を選んでください。"
                )
                with gr.Accordion("生成設定", open=False):
                    with gr.Row():
                        seed = gr.Number(
                            value=42, label="Seed", precision=0, minimum=0, maximum=2**32 - 1
                        )
                        steps = gr.Slider(4, 64, value=32, step=1, label="生成ステップ数")
                        cfg = gr.Slider(0, 10, value=3, step=0.1, label="CFG")
                        max_seconds = gr.Slider(
                            2, 60, value=20, step=1, label="生成する長さの上限（秒）"
                        )
                generate = gr.Button(
                    "この特徴で生成", variant="primary", interactive=not initial.signed
                )
                with gr.Row():
                    before = gr.Audio(label="編集前の音声", type="filepath", interactive=False)
                    after = gr.Audio(label="編集後の音声", type="filepath", interactive=False)
                generation_status = gr.Markdown()
                settings = gr.File(label="生成設定・特徴の強度（JSON）", interactive=False)

                common_outputs = [
                    snapshot,
                    table,
                    summary,
                    chart,
                    generate,
                    index,
                    strength,
                    slider,
                    before,
                    after,
                    settings,
                    generation_status,
                ]

                def clear(name):
                    return (
                        None,
                        [],
                        feature_view(None, [])[0],
                        "",
                        gr.Button(interactive=not runtime.choices[name].signed),
                        index_control(name),
                        strength_control(name, 0),
                        slider_control(name, 0),
                        None,
                        None,
                        None,
                        "",
                    )

                def show_features(name, state):
                    rows = original_rows(state)
                    status, figure = feature_view(state, rows)
                    first_index, _, first_value = rows[0] if rows else (0, 0, 0)
                    return (
                        state,
                        rows,
                        status,
                        figure,
                        gr.Button(interactive=True),
                        index_control(name, first_index, len(state["features"])),
                        strength_control(name, first_value),
                        slider_control(name, first_value),
                        None,
                        None,
                        None,
                        "",
                    )

                @user_errors
                def extract_features(audio_path, name, progress=gr.Progress()):
                    return show_features(name, runtime.extract(audio_path, name, progress))

                @user_errors
                def load_character(key, name, progress=gr.Progress()):
                    if key is None:
                        return clear(name)
                    return show_features(name, runtime.character_snapshot(name, key, progress))

                @user_errors
                def draw_features(name, count, current, progress=gr.Progress()):
                    if count is None:
                        raise ValueError("抽選する特徴数を入力してください。")
                    character_key = (
                        current.get("character")
                        if current and current["model_name"] == name
                        else None
                    )
                    state = runtime.random_snapshot(
                        name, progress, count=count, character=character_key
                    )
                    return (
                        *show_features(name, state),
                        gr.update(value=state.get("character")),
                        None,
                    )

                def switch_model(name):
                    choice = runtime.choices[name]
                    with_audio = choice.resampler is not None
                    return (
                        *clear(name),
                        gr.update(
                            choices=list(choice.characters),
                            value=None,
                            visible=not with_audio,
                            info=character_hint(choice),
                        ),
                        gr.update(visible=True)
                        if with_audio
                        else gr.update(value=None, visible=False),
                        gr.update(visible=with_audio),
                        draw_count_control(choice),
                        gr.update(visible=choice.sample_k is not None),
                        gr.update(visible=not choice.signed),
                    )

                def ensure_state(state, name, audio_path, progress=lambda *args, **kwargs: None):
                    if state is None:
                        if audio_path:
                            raise ValueError(
                                "音声から特徴を抽出するか、「参照なしで開始」を押してください。"
                            )
                        return runtime.manual_snapshot(name, progress)
                    if state["model_name"] != name:
                        raise ValueError(
                            "SAEを変更しました。選択したモデルで開始し直してください。"
                        )
                    return state

                @user_errors
                def start_manual(name, progress=gr.Progress()):
                    state = runtime.manual_snapshot(name, progress)
                    return (*show_features(name, state), None)

                @user_errors
                def update_feature(state, rows, selected, value, name, audio_path):
                    state = ensure_state(state, name, audio_path)
                    result = set_feature(state, rows, selected, value)
                    status, figure = feature_view(state, result)
                    return (
                        state,
                        result,
                        status,
                        figure,
                        slider_control(name, value),
                    )

                @user_errors
                def reset_features(state, name, audio_path):
                    state = ensure_state(state, name, audio_path)
                    rows = original_rows(state)
                    status, figure = feature_view(state, rows)
                    selected, _, value = rows[0] if rows else (0, 0, 0)
                    return (
                        state,
                        rows,
                        status,
                        figure,
                        selected,
                        value,
                        slider_control(name, value),
                    )

                @user_errors
                def select_feature(state, rows, name, audio_path, evt: gr.SelectData):
                    state = ensure_state(state, name, audio_path)
                    edited_features(state, rows)
                    row_index = evt.index[0] if isinstance(evt.index, (tuple, list)) else evt.index
                    row = rows[row_index]
                    selected = feature_index(row[0], len(state["features"]))
                    value = float(row[2])
                    return (
                        state,
                        selected,
                        value,
                        slider_control(name, value, float(state["features"][selected])),
                    )

                @user_errors
                def inspect_index(state, rows, selected, name, audio_path):
                    state = ensure_state(state, name, audio_path)
                    values = edited_features(state, rows)
                    selected = feature_index(selected, len(values))
                    value = float(values[selected])
                    return (
                        state,
                        value,
                        slider_control(name, value, float(state["features"][selected])),
                    )

                @user_errors
                def refresh_features(state, rows, name, audio_path):
                    state = ensure_state(state, name, audio_path)
                    status, figure = feature_view(state, rows)
                    return state, status, figure

                @user_errors
                def synthesize(
                    state,
                    rows,
                    name,
                    audio_path,
                    prompt,
                    random_seed,
                    num_steps,
                    guidance,
                    mode,
                    fixed_seconds,
                    limit,
                    with_original,
                    progress=gr.Progress(),
                ):
                    state = ensure_state(state, name, audio_path, progress)
                    original_audio, edited_audio, settings_path, result = runtime.generate(
                        state,
                        rows,
                        name,
                        audio_path,
                        prompt,
                        random_seed,
                        num_steps,
                        guidance,
                        mode,
                        fixed_seconds,
                        limit,
                        with_original,
                        progress,
                    )
                    durations = result["generated_seconds"]
                    original_info = (
                        f"編集前 {durations[0]:.2f}秒 ／ " if durations[0] is not None else ""
                    )
                    activity = "非ゼロ" if state.get("signed") else "活性"
                    status = f"**生成完了** · {name} · {activity} {result['active_features']}特徴 · Seed {result['seed']}\n\n{original_info}編集後 {durations[1]:.2f}秒 · 処理時間 {result['elapsed_seconds']:.1f}秒"
                    return state, original_audio, edited_audio, settings_path, status

                reference.input(
                    clear,
                    inputs=[model],
                    outputs=common_outputs,
                    queue=False,
                    api_visibility="private",
                )
                model.change(
                    switch_model,
                    inputs=[model],
                    outputs=[
                        *common_outputs,
                        character,
                        reference,
                        extract,
                        draw_count,
                        draw,
                        manual,
                    ],
                    queue=False,
                    api_visibility="private",
                )
                character.input(
                    load_character,
                    inputs=[character, model],
                    outputs=common_outputs,
                    concurrency_id="palette_gpu",
                    api_name="load_character",
                )
                draw.click(
                    draw_features,
                    inputs=[model, draw_count, snapshot],
                    outputs=[*common_outputs, character, reference],
                    concurrency_id="palette_gpu",
                    api_name="draw_features",
                )
                extract.click(
                    extract_features,
                    inputs=[reference, model],
                    outputs=common_outputs,
                    concurrency_id="palette_gpu",
                    api_name="extract_features",
                )
                manual.click(
                    start_manual,
                    inputs=[model],
                    outputs=[*common_outputs, reference],
                    concurrency_id="palette_gpu",
                    api_name="start_manual",
                ).then(
                    lambda: gr.update(value=None),
                    outputs=character,
                    queue=False,
                    api_visibility="private",
                )
                table.select(
                    select_feature,
                    inputs=[snapshot, table, model, reference],
                    outputs=[snapshot, index, strength, slider],
                    concurrency_id="palette_gpu",
                    api_visibility="private",
                )
                table.input(
                    refresh_features,
                    inputs=[snapshot, table, model, reference],
                    outputs=[snapshot, summary, chart],
                    concurrency_id="palette_gpu",
                    api_visibility="private",
                )
                index.input(
                    inspect_index,
                    inputs=[snapshot, table, index, model, reference],
                    outputs=[snapshot, strength, slider],
                    concurrency_id="palette_gpu",
                    api_name="inspect_feature",
                )
                slider.input(
                    lambda value: value,
                    inputs=slider,
                    outputs=strength,
                    queue=False,
                    api_visibility="private",
                )
                strength.input(
                    lambda value, name: slider_control(name, value or 0),
                    inputs=[strength, model],
                    outputs=slider,
                    queue=False,
                    api_visibility="private",
                )
                apply.click(
                    update_feature,
                    inputs=[snapshot, table, index, strength, model, reference],
                    outputs=[snapshot, table, summary, chart, slider],
                    concurrency_id="palette_gpu",
                    api_name="set_feature",
                )
                reset.click(
                    reset_features,
                    inputs=[snapshot, model, reference],
                    outputs=[snapshot, table, summary, chart, index, strength, slider],
                    concurrency_id="palette_gpu",
                    api_name="reset_features",
                )
                duration_mode.change(
                    lambda mode: gr.Number(visible=mode == "秒数を指定"),
                    inputs=duration_mode,
                    outputs=seconds,
                    queue=False,
                    api_visibility="private",
                )
                generate.click(
                    synthesize,
                    inputs=[
                        snapshot,
                        table,
                        model,
                        reference,
                        text,
                        seed,
                        steps,
                        cfg,
                        duration_mode,
                        seconds,
                        max_seconds,
                        compare,
                    ],
                    outputs=[snapshot, before, after, settings, generation_status],
                    concurrency_id="palette_gpu",
                    api_name="generate",
                )
            with gr.Tab("特徴を探索", id="explorer"):
                from irodori_tts.palette_explorer import ExplorerStore
                from irodori_tts.palette_explorer_ui import build_explorer

                build_explorer(
                    ExplorerStore(runtime.root / "webui/explorer", runtime.choices), user_errors
                )
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root")
    parser.add_argument("--resampler", type=Path)
    parser.add_argument("--sae", type=Path)
    parser.add_argument("--name", default="custom_sae")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7862)
    args = parser.parse_args()
    if bool(args.sae) != bool(args.resampler):
        parser.error("--resampler と --sae は両方指定してください。")
    root = configure_cache(args.cache_root)
    workspace = Path(__file__).resolve().parent
    webui_dir = root / "webui" if args.cache_root else workspace / "outputs/palette_webui"
    tmp_dir = webui_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = os.environ["TMPDIR"] = os.environ["GRADIO_TEMP_DIR"] = str(tmp_dir)
    os.environ.setdefault("MPLCONFIGDIR", str(root / "webui/matplotlib"))
    import gradio as gr

    choices = discover_models(workspace)
    if args.sae:
        choices[args.name] = ModelChoice(args.name, args.resampler.resolve(), args.sae.resolve())
    runtime = PaletteRuntime(
        root, choices, args.device, args.precision, output=webui_dir / "outputs"
    )
    demo = build_ui(runtime)
    demo.queue(default_concurrency_limit=1, max_size=16)
    demo.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=False,
        css=CSS,
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
        allowed_paths=[str(runtime.output), str(runtime.root / "webui/explorer/audio")],
        max_file_size="100mb",
        state_session_capacity=32,
        show_error=True,
        footer_links=[],
    )


if __name__ == "__main__":
    main()
