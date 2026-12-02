"""Visual language of the app: one place for every color, the CSS, and small HTML helpers.

Dark reading-room surface. Color is reserved for meaning:
- blue / orange  identify the two models (validated as a colorblind-safe pair on this surface)
- gold           is Polare's star: guidance, brighter = more reliable
- status colors  only for states (confirmed, contradicted, cancer in the demo reveal)
- violet         reference annotations that come with a dataset (never a model, never Polare)
Text always uses the text tokens, never a data color.
"""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"

BG, PANEL, RAISED, BORDER = "#0b0e13", "#121720", "#19202b", "#252e3b"
TEXT, TEXT_2, MUTED = "#e8edf3", "#aab4c1", "#748192"
GRID, AXIS = "#1c2430", "#2f3948"
GOLD = "#fab219"
MODEL_COLORS = {"model_a": "#3987e5", "model_b": "#d95926"}
NEUTRAL_MARK = "#55616f"   # de-emphasized series
REFERENCE = "#b79cf2"      # a dataset's own reference annotations: squares, never circles
TRUST_COLORS = {"high": GOLD, "moderate": "#c3ccd8", "low": "#66727f"}
TRUST_LABEL = {"high": "Close look", "moderate": "Mixed record", "low": "Low yield"}
STATUS = {"good": "#0ca30c", "warning": GOLD, "serious": "#ec835a", "critical": "#d03b3b"}
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, monospace"

CSS = f"""
<style>
.block-container {{ padding-top: 3.6rem; padding-bottom: 2.5rem; max-width: 1680px; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 1.2rem; }}
.pl-title {{ font-size: 20px; font-weight: 600; color: {TEXT}; margin: 0 0 2px; }}
.pl-sub {{ font-size: 13px; color: {TEXT_2}; margin: 0 0 14px; max-width: 980px; line-height: 1.5; }}
.pl-h {{ font-size: 12px; font-weight: 600; letter-spacing: .07em; text-transform: uppercase; color: {MUTED};
        margin: 18px 0 8px; }}
.pl-row {{ display: flex; flex-wrap: wrap; gap: 6px 8px; align-items: center; }}
.pl-chip {{ display: inline-flex; align-items: center; gap: 6px; padding: 2px 10px; border: 1px solid {BORDER};
           border-radius: 999px; font-size: 12px; line-height: 20px; color: {TEXT_2}; background: {RAISED};
           white-space: nowrap; }}
.pl-chip b {{ color: {TEXT}; font-weight: 600; }}
.pl-dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex: none; }}
.pl-ring {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; flex: none; border: 2px solid; }}
.pl-card {{ border: 1px solid {BORDER}; background: {PANEL}; border-radius: 8px; padding: 11px 14px;
           margin-bottom: 8px; font-size: 13.5px; line-height: 1.5; color: {TEXT}; }}
.pl-card.high {{ border-left: 3px solid {GOLD}; }}
.pl-card.moderate {{ border-left: 3px solid {TRUST_COLORS['moderate']}; }}
.pl-card.low {{ border-left: 3px solid {TRUST_COLORS['low']}; }}
.pl-card.note {{ border-left: 3px solid {AXIS}; }}
.pl-card .meta {{ margin-top: 6px; font-size: 12px; color: {MUTED}; }}
.pl-line {{ font-size: 15px; line-height: 1.4; color: {TEXT}; margin-top: 6px; }}
.pl-card > .pl-line:first-child {{ margin-top: 0; }}
.pl-note {{ display: flex; align-items: flex-start; gap: 9px; font-size: 15px; line-height: 1.4; }}
.pl-bang {{ display: inline-flex; align-items: center; justify-content: center; flex: none; width: 17px;
           height: 17px; margin-top: 2px; border: 1.5px solid {TRUST_COLORS['moderate']}; border-radius: 50%;
           font-size: 11px; font-weight: 700; color: {TEXT}; }}
details.pl-why {{ margin-top: 7px; }}
details.pl-why > summary {{ cursor: pointer; width: fit-content; font-size: 12px; color: {TEXT_2}; }}
details.pl-why > summary:hover {{ color: {TEXT}; }}
details.pl-why .said {{ margin-top: 8px; font-size: 13px; color: {TEXT_2}; }}
details.pl-why .pl-kv {{ grid-template-columns: minmax(120px, 30%) 1fr; gap: 5px 12px; margin-top: 8px;
                        padding-top: 8px; border-top: 1px solid {BORDER}; font-size: 12.5px; line-height: 1.45; }}
.pl-nudge {{ display: flex; gap: 12px; align-items: flex-start; border: 1px solid #5c4a17; background: #1d1809;
            border-radius: 8px; padding: 11px 14px; font-size: 13.5px; color: {TEXT}; line-height: 1.5; }}
.pl-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }}
.pl-stat {{ border: 1px solid {BORDER}; background: {PANEL}; border-radius: 8px; padding: 12px 14px; }}
.pl-stat .l {{ font-size: 12px; color: {MUTED}; }}
.pl-stat .v {{ font-size: 26px; font-weight: 600; color: {TEXT}; line-height: 1.25; }}
.pl-stat .s {{ font-size: 12px; color: {TEXT_2}; }}
.pl-stat.on {{ border-color: {TEXT_2}; background: {RAISED}; }}
.pl-cap {{ font-size: 12px; line-height: 1.45; color: {TEXT_2}; margin: 0 0 12px; }}
.pl-cap b {{ color: {TEXT}; font-weight: 600; }}
[data-testid="stBaseButton-tertiary"] {{ min-height: 0; padding: 0 2px; margin: -4px 0 8px; }}
[data-testid="stBaseButton-tertiary"] p {{ font-size: 12.5px; color: {TEXT_2}; }}
[data-testid="stBaseButton-tertiary"]:hover p {{ color: {TEXT}; }}
.pl-mono {{ font-family: {MONO}; }}
.pl-muted {{ color: {MUTED}; font-size: 12px; }}
.pl-pre {{ white-space: pre-wrap; font-family: {MONO}; font-size: 12.5px; line-height: 1.55; color: {TEXT_2};
          background: #0e1219; border: 1px solid {BORDER}; border-radius: 8px; padding: 12px 14px; margin: 0 0 8px; }}
.pl-kv {{ display: grid; grid-template-columns: 180px 1fr; gap: 4px 12px; font-size: 13px; }}
.pl-kv .k {{ color: {MUTED}; }}
.pl-kv .v {{ color: {TEXT}; }}
.pl-flow {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; }}
.pl-flow .step {{ border: 1px solid {BORDER}; background: {PANEL}; border-radius: 8px; padding: 10px 12px; }}
.pl-flow .n {{ font-size: 11px; color: {MUTED}; letter-spacing: .07em; text-transform: uppercase; }}
.pl-flow .t {{ font-size: 13.5px; font-weight: 600; color: {TEXT}; margin: 2px 0; }}
.pl-flow .d {{ font-size: 12px; color: {TEXT_2}; line-height: 1.45; }}
.pl-foot {{ margin-top: 26px; padding-top: 10px; border-top: 1px solid {BORDER}; font-size: 12px; color: {MUTED}; }}
a.pl-link {{ color: {TEXT_2}; text-decoration: underline; text-decoration-color: {AXIS}; }}
</style>
"""


def inject() -> None:
    st.html(CSS)


def esc(text) -> str:
    return html.escape(str(text))


def star(level: str = "high", size: int = 14) -> str:
    """Polare's star. Brightness carries trust: gold, pale, then a gray outline."""
    glyph = "\u2727" if level == "low" else "\u2726"
    return f'<span style="color:{TRUST_COLORS[level]};font-size:{size + 2}px;line-height:1">{glyph}</span>'


def chip(text: str, title: str = "", dot: str | None = None, ring: str | None = None, strong: str = "") -> str:
    mark = (f'<span class="pl-dot" style="background:{dot}"></span>' if dot else
            f'<span class="pl-ring" style="border-color:{ring}"></span>' if ring else "")
    body = f"{esc(text)} <b>{esc(strong)}</b>" if strong else esc(text)
    return f'<span class="pl-chip" title="{esc(title)}">{mark}{body}</span>'


def row(*chips: str) -> str:
    return '<div class="pl-row">' + "".join(chips) + "</div>"


def title(text: str, sub: str = "") -> None:
    st.html(f'<div class="pl-title">{esc(text)}</div>' + (f'<div class="pl-sub">{esc(sub)}</div>' if sub else ""))


def heading(text: str) -> None:
    st.html(f'<div class="pl-h">{esc(text)}</div>')


def stats(items: list[tuple[str, str, str]], on: int | None = None) -> None:
    """Row of stat tiles: (label, value, small print). `on` outlines one tile as the current selection."""
    tiles = "".join(f'<div class="pl-stat{" on" if i == on else ""}"><div class="l">{esc(lab)}</div>'
                    f'<div class="v">{esc(val)}</div><div class="s">{esc(sub)}</div></div>'
                    for i, (lab, val, sub) in enumerate(items))
    st.html(f'<div class="pl-grid">{tiles}</div>')


def card(body_html: str, tone: str = "", meta_html: str = "") -> str:
    meta = f'<div class="meta">{meta_html}</div>' if meta_html else ""
    return f'<div class="pl-card {tone}">{body_html}{meta}</div>'


def line(text: str) -> str:
    """The one plain sentence a card leads with."""
    return f'<div class="pl-line">{esc(text)}</div>'


def note(text: str) -> str:
    """A caution line for the exam: an exclamation badge and one sentence."""
    return f'<div class="pl-note"><span class="pl-bang">!</span><div>{esc(text)}</div></div>'


def why(rows, said: str = "") -> str:
    """The deeper view behind a line: the counts, closed until the reader opens it.
    `said` is optional prose (the LLM's wording) shown above the counts."""
    if not rows and not said:
        return ""
    lead = f'<div class="said">{esc(said)}</div>' if said else ""
    body = "".join(f'<div class="k">{esc(r.label)}</div><div class="v">{esc(r.text)}</div>' for r in rows)
    return f'<details class="pl-why"><summary>Why</summary>{lead}<div class="pl-kv">{body}</div></details>'


def footer(text: str | None = None) -> None:
    """The line under every page. `text` replaces it when the page shows another data source."""
    text = text or ("Synthetic data and placeholder models. Decision support only: "
                    "Polare never states a diagnosis or a BI-RADS assessment.")
    st.html(f'<div class="pl-foot">{esc(text)}</div>')


def style_figure(fig, height: int, legend: bool = False):
    """Shared chart chrome: recessive hairline grid, text tokens, no toolbar clutter."""
    fig.update_layout(
        height=height, margin=dict(l=8, r=16, t=30, b=8), paper_bgcolor=PANEL, plot_bgcolor=PANEL,
        font=dict(family=FONT, color=TEXT_2, size=12), showlegend=legend,
        legend=dict(orientation="h", y=1.12, x=0, font=dict(color=TEXT_2), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=RAISED, bordercolor=BORDER, font=dict(family=FONT, color=TEXT, size=12.5)),
        title=dict(font=dict(size=13, color=TEXT), x=0, xanchor="left", pad=dict(l=8)),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=MUTED))
    return fig


PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}
