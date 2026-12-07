"""Interactive Plotly specifications for held-out SAE activation counts."""

import json
import math

from gradio.components.plot import PlotData


def activation_plots(stats):
    """Use Gradio's native Plotly payload; no plotting package is needed at runtime."""
    n, count = stats["clips"], stats["features"]
    hits, top = stats["hits"], stats["top_indices"]

    def figure(traces, xaxis, yaxis, *, height=560, left=70, empty=False):
        layout = {
            "autosize": True,
            "height": height,
            "margin": {"l": left, "r": 24, "t": 48, "b": 64},
            "paper_bgcolor": "#ffffff",
            "plot_bgcolor": "#ffffff",
            "font": {"family": "system-ui, sans-serif", "size": 12, "color": "#172c43"},
            "showlegend": False,
            "xaxis": {"gridcolor": "#e2e8f0", "automargin": True, **xaxis},
            "yaxis": {"gridcolor": "#e2e8f0", "automargin": True, **yaxis},
        }
        if empty:
            layout["annotations"] = [
                {
                    "text": "対象の音声がありません" if not n else "この範囲では発火していません",
                    "xref": "paper",
                    "yref": "paper",
                    "x": 0.5,
                    "y": 0.5,
                    "showarrow": False,
                }
            ]
        return PlotData(
            type="plotly",
            plot=json.dumps(
                {"data": traces, "layout": layout}, ensure_ascii=False, allow_nan=False
            ),
        )

    ranking = figure(
        [
            {
                "type": "bar",
                "orientation": "h",
                "x": [hits[i] for i in top],
                "y": [f"#{i}" for i in top],
                "customdata": [[i, 100 * hits[i] / n] for i in top],
                "text": [str(hits[i]) for i in top],
                "textposition": "outside",
                "cliponaxis": False,
                "marker": {"color": "#2563eb"},
                "hovertemplate": f"#%{{customdata[0]}}<br>%{{x}} / {n}音声<br>発火率 %{{customdata[1]:.2f}}%<extra></extra>",
            }
        ],
        {
            "title": {"text": "発火した音声数"},
            "range": [0, max(stats["maximum"] * 1.18, 1)],
            "dtick": 1 if stats["maximum"] <= 10 else None,
        },
        {
            "title": {"text": "特徴インデックス"},
            "type": "category",
            "autorange": "reversed",
            "dtick": 1,
        },
        left=90,
        empty=not top,
    )

    # Keep zero-firing features in the distribution. Log scale makes the rare
    # tail readable without allowing the large zero bin to hide it.
    histogram = stats["histogram"]
    bins = [i for i, value in enumerate(histogram) if value] if n else []
    distribution = figure(
        [
            {
                "type": "bar",
                "x": bins,
                "y": [histogram[i] for i in bins],
                "customdata": [100 * histogram[i] / count for i in bins],
                "marker": {"color": ["#64748b" if i == 0 else "#0f766e" for i in bins]},
                "hovertemplate": "発火 %{x}回<br>%{y:,}特徴<br>全特徴の %{customdata:.2f}%<extra></extra>",
            }
        ],
        {
            "title": {"text": "1特徴が発火した音声数（0回を含む）"},
            "range": [-0.6, max(stats["maximum"] + 0.6, 1.5)],
            "dtick": 1 if stats["maximum"] <= 10 else None,
        },
        {
            "title": {"text": "特徴数（対数軸）"},
            "type": "log",
            "range": [-0.3, math.log10(max(histogram)) + 0.2],
            "tickvals": [1, 10, 100, 1000, 10000],
            "ticktext": ["1", "10", "100", "1,000", "10,000"],
        },
        left=80,
        empty=not n,
    )
    indices = figure(
        [
            {
                "type": "scattergl",
                "mode": "markers",
                "x": list(range(count)) if n else [],
                "y": hits if n else [],
                "customdata": [100 * value / n for value in hits] if n else [],
                "marker": {"color": "#2563eb", "size": 4, "opacity": 0.65},
                "hovertemplate": f"#%{{x}}<br>%{{y}} / {n}音声<br>発火率 %{{customdata:.2f}}%<extra></extra>",
            }
        ],
        {"title": {"text": "特徴インデックス"}, "range": [-0.5, count - 0.5]},
        {"title": {"text": "発火した音声数"}, "rangemode": "tozero"},
        height=300,
        empty=not n,
    )
    if not n:
        summary = "この範囲に音声がないため、発火頻度を集計できません。"
    else:
        most = (
            f"**#{top[0]}** · **{stats['maximum']}/{n}音声（{100 * stats['maximum'] / n:.2f}%）**"
            if top
            else "なし"
        )
        ties = sum(value == stats["maximum"] for value in hits) if top else 0
        if ties > 1:
            most += f"（同率{ties}特徴）"
        summary = (
            f"発火あり **{stats['active']:,}/{count:,}特徴（{100 * stats['active'] / count:.2f}%）**"
            f"　／　この範囲で未発火 **{stats['inactive']:,}特徴（{100 * stats['inactive'] / count:.2f}%）**\n\n"
            f"最多発火：{most}\n\n"
            f"1特徴あたりの発火回数：平均 **{stats['mean']:.2f}回** · 中央値 **{stats['median']:g}回**（未発火も含む）"
            f"　／　発火回数の合計 **{stats['total_firings']:,}回**"
        )
    return summary, ranking, distribution, indices
