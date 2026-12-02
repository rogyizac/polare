"""The four-view mammogram display with AI marks and Polare's stars drawn on top.

Hanging: R CC | L CC | R MLO | L MLO, each pair back to back (chest walls touching).
Marks arrive in the canonical frame (x from the chest wall) and are mirrored here for
the right breast, exactly like the image.
"""

from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image, ImageDraw, ImageFont

import theme
from polare.contracts import AIMark, TrustCard
from polare.data import geometry as geo
from polare.data.models import label

ASPECT = 1.25                                   # panel height / width
OFFSETS = {("R", "CC"): 0.0, ("L", "CC"): 1.0, ("R", "MLO"): 2.08, ("L", "MLO"): 3.08}
TOTAL_WIDTH = 4.08
SHORT = {"mass": "Mass", "calcification": "Calc", "asymmetry": "Asym", "architectural_distortion": "Dist",
         "unknown": "Hot spot"}
STAR_SIZE = {"high": 19, "moderate": 16, "low": 14}


def _xy(laterality: str, view: str, x: float, y: float) -> tuple[float, float]:
    x0 = OFFSETS[(laterality, view)]
    return (x0 + (1 - x if laterality == "R" else x)), ASPECT * (1 - y)


def _wrap(text: str, width: int = 54) -> str:
    return "<br>".join(textwrap.wrap(text, width))


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def exam_figure(uris: dict[tuple[str, str], str], marks: pd.DataFrame, cards: dict[tuple[str, str], TrustCard],
                show_ai: bool, show_polare: bool, truth: dict | None = None, height: int = 440,
                image_label: str = "SYNTHETIC IMAGE", reference: list | None = None,
                mark_note: str = "") -> go.Figure:
    """`image_label` names where the pixels come from. `reference` is a list of a dataset's own
    annotation boxes (canonical frame); they are drawn as dotted squares in their own color.
    `mark_note` is added to every mark's hover text, for example to say that the marks are simulated.
    `truth` is the demo's answer key; `truth["xy"]` (view -> point) says where to draw its cancer when
    the image is not the drawing the answer key was made for."""
    fig = go.Figure()
    for (lat, view), x0 in OFFSETS.items():
        fig.add_layout_image(dict(source=uris[(lat, view)], xref="x", yref="y", x=x0, y=ASPECT, sizex=1,
                                  sizey=ASPECT, sizing="stretch", layer="below", xanchor="left", yanchor="top"))
        outer = x0 + (0.03 if lat == "R" else 0.97)
        fig.add_annotation(x=outer, y=ASPECT - 0.04, text=f"{lat} {view}", showarrow=False,
                           xanchor="left" if lat == "R" else "right", yanchor="top",
                           font=dict(size=12, color=theme.TEXT_2, family=theme.MONO))
    for x_mid in (1.0, 3.08):
        fig.add_annotation(x=x_mid, y=0.03, text=image_label, showarrow=False, yanchor="bottom",
                           font=dict(size=10, color=theme.MUTED, family=theme.MONO),
                           bgcolor="rgba(0,0,0,0.65)", borderpad=2)

    if show_ai:
        for level in ("low", "moderate", "high"):   # brightest stars drawn last, on top
            _add_marks(fig, marks, cards, show_polare, level, mark_note)
    if reference:   # with model marks on screen the boxes stay but their text moves to the hover: no pile-up
        _add_reference(fig, reference, labels=not show_ai)
    if truth and truth.get("cancer"):
        placed = truth.get("xy") or {view: geo.site_xy(truth["site"], view) for view in ("CC", "MLO")}
        for view, (x, y) in placed.items():
            X, Y = _xy(truth["laterality"], view, x, y)
            fig.add_trace(go.Scatter(x=[X], y=[Y], mode="markers", hoverinfo="text",
                                     hovertext="Cancer within 12 months (simulated answer key)",
                                     marker=dict(symbol="x-thin", size=16,
                                                 line=dict(color=theme.STATUS["critical"], width=3))))

    fig.update_xaxes(range=[0, TOTAL_WIDTH], visible=False, fixedrange=True)
    fig.update_yaxes(range=[0, ASPECT], visible=False, fixedrange=True, scaleanchor="x", scaleratio=1)
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#000000",
                      plot_bgcolor="#000000", showlegend=False, dragmode=False, hoverdistance=28,
                      hoverlabel=dict(bgcolor=theme.RAISED, bordercolor=theme.AXIS, align="left",
                                      font=dict(family=theme.FONT, color=theme.TEXT, size=13)))
    return fig


def _add_marks(fig: go.Figure, marks: pd.DataFrame, cards: dict, show_polare: bool, level: str,
               note: str = "") -> None:
    xs, ys, hover, sx, sy, shover = [], [], [], [], [], []
    for m in marks.itertuples():
        card = cards.get((m.model_id, m.mark_id))
        mark_level = card.trust_level.value if card else "moderate"
        if mark_level != level:
            continue
        color = theme.MODEL_COLORS.get(m.model_id, theme.TEXT_2)
        dim = 0.5 if (show_polare and level == "low") else 1.0   # low-yield marks step back
        X, Y = _xy(m.laterality, m.view, m.x, m.y)
        r = m.radius
        if m.finding_type == "unknown":   # Grad-CAM hot spot: a soft warm blob, no outline
            for frac, alpha in ((1.0, 0.13), (0.68, 0.17), (0.38, 0.24)):
                fig.add_shape(type="circle", x0=X - r * frac, x1=X + r * frac, y0=Y - r * frac, y1=Y + r * frac,
                              line=dict(width=0), fillcolor=_rgba(color, alpha * dim), layer="above")
        else:                             # detector region: a ring
            fig.add_shape(type="circle", x0=X - r, x1=X + r, y0=Y - r, y1=Y + r, layer="above",
                          line=dict(color=_rgba(color, dim), width=3 if (show_polare and level == "high") else 2))
        text = f"{SHORT.get(m.finding_type, m.finding_type)} {m.score:.0f}"
        gradcam = m.finding_type == "unknown"   # hot-spot labels sit above, region labels below: no collisions
        fig.add_annotation(x=X, y=Y + r + 0.012 if gradcam else Y - r - 0.012, text=text, showarrow=False,
                           yanchor="bottom" if gradcam else "top", opacity=max(dim, 0.6),
                           font=dict(size=11, color=theme.TEXT, family=theme.MONO),
                           bgcolor="rgba(11,14,19,0.70)", borderpad=2)
        xs.append(X)
        ys.append(Y)
        kind = "Grad-CAM hot spot" if m.finding_type == "unknown" else m.finding_type.replace("_", " ")
        hover.append(f"<b>{label(m.model_id)}</b> {m.model_version}<br>{kind} · score {m.score:.0f}"
                     + (f"<br>{note}" if note else ""))
        if show_polare and card:
            side = -1 if gradcam else 1   # stars of the two models sit on opposite shoulders
            sx.append(X + side * (0.72 * r + 0.012))
            sy.append(Y + (0.2 * r if gradcam else 0.72 * r + 0.012))
            shover.append(f"<b>Polare · {theme.TRUST_LABEL[level]}</b><br>{_wrap(card.line or card.message)}")
    if xs:   # invisible, generous hover target on each mark
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", hovertext=hover, hoverinfo="text",
                                 marker=dict(size=26, color="rgba(0,0,0,0)")))
    if sx:
        color = theme.TRUST_COLORS[level]
        fig.add_trace(go.Scatter(
            x=sx, y=sy, mode="markers", hovertext=shover, hoverinfo="text",
            marker=dict(symbol="star-diamond-open" if level == "low" else "star-diamond", size=STAR_SIZE[level],
                        color=color, line=dict(color="#0b0e13" if level != "low" else color,
                                               width=1.5 if level != "low" else 2))))


def _add_reference(fig: go.Figure, boxes: list, labels: bool = True) -> None:
    """A dataset's reference annotations: dotted squares with the recorded label. Not model output.
    The label is written above the box and runs toward the nipple, so it never crosses the chest wall
    into the other breast's panel. `labels=False` keeps it for the hover text only."""
    xs, ys, hover = [], [], []
    for b in boxes:
        (xa, ya), (xb, yb) = _xy(b.laterality, b.view, b.x0, b.y0), _xy(b.laterality, b.view, b.x1, b.y1)
        x0, x1, y0, y1 = min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb)
        text = ", ".join(b.labels)
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, layer="above",
                      line=dict(color=theme.REFERENCE, width=2, dash="dot"))
        if labels:
            right_breast = b.laterality == "R"   # its panel is mirrored: the nipple is to the left
            fig.add_annotation(x=x1 if right_breast else x0, y=y1 + 0.012, text=text, showarrow=False,
                               xanchor="right" if right_breast else "left", yanchor="bottom",
                               font=dict(size=11, color=theme.REFERENCE, family=theme.MONO),
                               bgcolor="rgba(11,14,19,0.80)", borderpad=2)
        xs.append((x0 + x1) / 2)
        ys.append((y0 + y1) / 2)
        recorded = f"<br>Recorded for this finding: {b.birads}" if b.birads else ""
        hover.append(f"<b>Reference annotation (dataset readers)</b><br>{text}{recorded}<br>Not model output")
    if xs:
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", hovertext=hover, hoverinfo="text",
                                 marker=dict(size=26, color="rgba(0,0,0,0)")))


def reference_legend_html(source: str) -> str:
    return theme.row(theme.chip(f"{source} reference annotation (dataset readers, not a model)",
                                ring=theme.REFERENCE))


def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def thumbnail(arr: np.ndarray, laterality: str, view: str, marks: list[AIMark], model_id: str,
              cancer_xy: tuple[float, float] | None = None, image_label: str = "SYNTHETIC IMAGE") -> Image.Image:
    """One view with one model's marks, for the past-case gallery. Same rules as the big viewer: a ring
    for a marked region, a soft blob for a Grad-CAM hot spot, mirrored for the right breast, labeled
    with where the pixels come from. `cancer_xy` draws the approximate area of the record's cancer."""
    img = Image.fromarray(arr[:, ::-1] if laterality == "R" else arr).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img, "RGBA")
    color = _rgb(theme.MODEL_COLORS.get(model_id, theme.TEXT_2))

    def at(x: float, y: float) -> tuple[float, float]:
        return ((1 - x) if laterality == "R" else x) * w, y * h

    for m in marks:
        cx, cy = at(m.x, m.y)
        r = m.radius * w
        if m.finding_type.value == "unknown":
            for frac, alpha in ((1.0, 0.16), (0.68, 0.22), (0.38, 0.30)):
                draw.ellipse([cx - r * frac, cy - r * frac, cx + r * frac, cy + r * frac],
                             fill=(*color, int(255 * alpha)))
        else:
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(*color, 255), width=5)
    if cancer_xy is not None:
        cx, cy = at(*cancer_xy)
        rx, ry = 0.11 * w, 0.13 * h
        for start in range(0, 360, 24):   # dashed: the report gives an area, not a point
            draw.arc([cx - rx, cy - ry, cx + rx, cy + ry], start, start + 13,
                     fill=(*_rgb(theme.STATUS["critical"]), 255), width=4)
    font = ImageFont.load_default(size=20)
    draw.text((w / 2, h - 8), image_label, fill=(*_rgb(theme.MUTED), 255), font=font, anchor="ms")
    draw.text((0.04 * w if laterality == "R" else 0.96 * w, 10), f"{laterality} {view}",
              fill=(*_rgb(theme.TEXT_2), 255), font=font, anchor="la" if laterality == "R" else "ra")
    return img


def legend_html(show_polare: bool, simulated: bool = False) -> str:
    a, b = theme.MODEL_COLORS["model_a"], theme.MODEL_COLORS["model_b"]
    tag = ", simulated" if simulated else ""
    chips = [theme.chip(f"Model A mark{tag}", ring=a), theme.chip(f"Model B hot spot (Grad-CAM{tag})", dot=b)]
    if show_polare:
        chips += [f'<span class="pl-chip">{theme.star(lv)} {theme.TRUST_LABEL[lv]}</span>'
                  for lv in ("high", "moderate", "low")]
    return theme.row(*chips)
