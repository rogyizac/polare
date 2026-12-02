"""Charts for the model pages. Thin marks, hairline grid, one job per color:
a model's color identifies it; gray recedes; nothing else is colored."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import theme
from polare.data.models import label

METRIC_LABEL = {"mark_precision": "Share of marks on a cancer", "sensitivity": "Share of cancers marked",
                "fp_per_exam": "False marks per exam"}


def _fmt(metric: str, v: float) -> str:
    return f"{v:.2f}" if metric == "fp_per_exam" else f"{v:.0%}" if v >= 0.1 or v == 0 else f"{v:.1%}"


def forest(rows: pd.DataFrame, metric: str, overall: float, color: str) -> go.Figure:
    """One dot per subgroup with its confidence interval, against the model's overall value.
    Subgroups that survived false-discovery control carry the model color; the rest recede."""
    flagged = rows.verdict.isin(["strength", "weakness"])
    order = pd.concat([rows[flagged].sort_values("rate", ascending=False), rows[~flagged]]).label.tolist()
    fig = go.Figure()
    for mask, c, name in [(~flagged, theme.NEUTRAL_MARK, "No reliable difference"),
                          (flagged, color, "Differs from the rest")]:
        d = rows[mask]
        fig.add_trace(go.Scatter(
            x=d.rate, y=d.label, mode="markers", name=name,
            marker=dict(size=10, color=c, line=dict(color=theme.PANEL, width=2)),
            error_x=dict(type="data", symmetric=False, array=d.ci_high - d.rate, arrayminus=d.rate - d.ci_low,
                         color=c, thickness=1.5, width=0),
            customdata=list(zip([_fmt(metric, v) for v in d.rate], [_fmt(metric, v) for v in d.ci_low],
                                [_fmt(metric, v) for v in d.ci_high], d.n, [_fmt(metric, v) for v in d.rest_rate],
                                d.verdict)),
            hovertemplate="<b>%{customdata[0]}</b>  %{y}<br>95% interval %{customdata[1]} to %{customdata[2]} · "
                          "n = %{customdata[3]:,}<br>everything else: %{customdata[4]} · %{customdata[5]}<extra></extra>"))
    fig.add_vline(x=overall, line=dict(color=theme.AXIS, width=1))
    fig.add_annotation(x=overall, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                       text=f"overall {_fmt(metric, overall)}", font=dict(size=11, color=theme.MUTED))
    theme.style_figure(fig, height=max(240, 27 * len(rows) + 70), legend=True)
    fig.update_xaxes(rangemode="tozero", tickformat=".2f" if metric == "fp_per_exam" else ".0%",
                     title=dict(text=METRIC_LABEL[metric], font=dict(size=12, color=theme.MUTED)))
    # subgroups that differ come first, then the rest in registry order
    fig.update_yaxes(showgrid=False, tickfont=dict(color=theme.TEXT_2, size=12), categoryorder="array",
                     categoryarray=order[::-1])
    return fig


def trends(ts: pd.DataFrame, model_id: str) -> go.Figure:
    """Three small charts on a shared time axis: burden now, accuracy once outcomes are in."""
    color = theme.MODEL_COLORS[model_id]
    panels = [("marks_per_exam", "Marks per exam", ".2f"), ("mark_precision", "Share of marks on a cancer", ".0%"),
              ("sensitivity", "Share of cancers marked", ".0%")]
    fig = make_subplots(rows=1, cols=3, subplot_titles=[p[1] for p in panels], horizontal_spacing=0.07)
    changes = ts[ts.model_version != ts.model_version.shift()].iloc[1:]
    pending = ts[~ts.complete]
    for i, (col, name, fmt) in enumerate(panels, start=1):
        d = ts.dropna(subset=[col])
        fig.add_trace(go.Scatter(
            x=d.quarter, y=d[col], mode="lines+markers", name=name, line=dict(color=color, width=2),
            marker=dict(size=8, color=color, line=dict(color=theme.PANEL, width=2)),
            customdata=list(zip(d.model_version, d.exams)),
            hovertemplate="<b>%{y:" + fmt + "}</b>  " + name.lower() +
                          "<br>%{x|%b %Y} quarter · %{customdata[0]} · %{customdata[1]:,} exams<extra></extra>"),
            row=1, col=i)
        for r in changes.itertuples():
            fig.add_vline(x=r.quarter, line=dict(color=theme.AXIS, width=1), row=1, col=i)
            fig.add_annotation(x=r.quarter, y=1.0, yref="y domain", xref=f"x{i if i > 1 else ''}", text=r.model_version,
                               showarrow=False, xanchor="left", yanchor="top", xshift=4,
                               font=dict(size=11, color=theme.TEXT_2, family=theme.MONO))
        if len(pending) and col != "marks_per_exam":
            fig.add_vrect(x0=pending.quarter.min() - pd.Timedelta(days=45), x1=ts.quarter.max() + pd.Timedelta(days=45),
                          fillcolor="rgba(255,255,255,0.035)", line_width=0, row=1, col=i)
            fig.add_annotation(x=pending.quarter.min(), y=0.04, yref="y domain", xref=f"x{i}", xanchor="left",
                               text="outcomes not in yet", showarrow=False, font=dict(size=11, color=theme.MUTED))
        fig.update_yaxes(tickformat=fmt, rangemode="tozero", row=1, col=i)
    theme.style_figure(fig, height=270)
    fig.update_annotations(font_color=theme.TEXT_2)
    for a in fig.layout.annotations[:3]:   # subplot titles
        a.update(font=dict(size=12.5, color=theme.TEXT), x=a.x - 0.14, xanchor="left")
    fig.update_xaxes(range=[ts.quarter.min() - pd.Timedelta(days=45), ts.quarter.max() + pd.Timedelta(days=45)],
                     tickformat="%Y", dtick="M12", showgrid=False)
    return fig


def head_to_head(h2h: pd.DataFrame, models: list[str]) -> go.Figure:
    """Share of cancers each model marked, by true lesion type, where both models ran."""
    d = h2h.iloc[::-1]
    names = [f"{str(t).replace('_', ' ').capitalize()} (n = {n})" for t, n in zip(d.finding_type, d.n)]
    fig = go.Figure()
    for m in reversed(models):   # reversed so the first model sits on top within each group
        fig.add_trace(go.Bar(
            y=names, x=d[m], orientation="h", name=label(m), marker=dict(color=theme.MODEL_COLORS[m], cornerradius=4),
            text=[f"{v:.0%}" for v in d[m]], textposition="outside", textfont=dict(color=theme.TEXT_2, size=12),
            cliponaxis=False, hovertemplate="<b>%{x:.0%}</b>  " + label(m) + " · %{y}<extra></extra>", width=0.34))
    theme.style_figure(fig, height=58 * len(d) + 70, legend=True)
    fig.update_layout(barmode="group", bargroupgap=0.12, legend=dict(traceorder="reversed"))
    fig.update_xaxes(range=[0, 1.08], tickformat=".0%", title=dict(text="Share of cancers marked",
                                                                   font=dict(size=12, color=theme.MUTED)))
    fig.update_yaxes(showgrid=False, tickfont=dict(color=theme.TEXT_2, size=12))
    return fig
