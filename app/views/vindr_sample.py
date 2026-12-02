"""The local VinDr-Mammo sample in the Reading room and Data curation pages (opt-in data source).

These exams have images, reader annotations and a synthetic report derived from them. They have
no pathology, no follow-up and no model output, so both pages show those as unavailable and never
read a recorded BI-RADS category or a reference box as an outcome or as model performance.
The UI only lays this out: the data, the report text and the wording come from polare.data.vindr.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import state
import theme
import viewer
from polare.data import vindr

SIDE_NAME = {"R": "right", "L": "left"}


def _sample() -> vindr.VindrSample | None:
    try:
        return state.vindr_sample()
    except vindr.SampleError as error:
        st.html(theme.card(theme.esc(str(error)), "note"))
        theme.footer(vindr.FOOTER)
        return None


def _both(values: dict[str, str]) -> str:
    """One recorded value if both breasts share it, otherwise right and left."""
    right, left = values.get("R") or "–", values.get("L") or "–"
    return right if right == left else f"R {right} · L {left}"


def _kv(pairs: list[tuple[str, str]]) -> str:
    cells = "".join(f'<div class="k">{theme.esc(k)}</div><div class="v">{theme.esc(v)}</div>' for k, v in pairs)
    return f'<div class="pl-kv">{cells}</div>'


def _annotation_text(study: vindr.Study, side: str) -> str:
    found = study.annotations(side)
    return "; ".join(f"{label} ({', '.join(views)})" for label, views in found) or "none localized"


def _report(study: vindr.Study, heading: str) -> None:
    theme.heading(heading)
    if not study.report:
        st.html(theme.card(theme.esc(vindr.NO_REPORT), "note"))
        return
    st.html(theme.row(theme.chip(vindr.REPORT_LABEL, ring=theme.REFERENCE)))
    st.html(f'<pre class="pl-pre">{theme.esc(study.report)}</pre>')


def _unavailable() -> None:
    for notice in vindr.UNAVAILABLE:
        head = f'<span class="pl-muted">{theme.esc(notice.title)}</span> &nbsp;{theme.chip("Unavailable")}'
        st.html(theme.card(head + theme.line(notice.line) + theme.why(notice.why), "note"))


def banner() -> None:
    """On pages built from the ledger: say that they do not cover the VinDr-Mammo sample."""
    if state.vindr_mode():
        st.html(theme.card(theme.note(vindr.BANNER.line) + theme.why(vindr.BANNER.why), "moderate"))


# ---------------------------------------------------------------- reading room

def _worklist(sample: vindr.VindrSample) -> None:
    ids = sample.ids()
    with st.sidebar:
        theme.heading("Worklist")
        st.html(f'<div class="pl-muted">{len(ids)} exams · {theme.esc(vindr.SOURCE)} · local sample</div>')
        st.selectbox("Exam", ids, key="vindr_exam")
        st.dataframe(pd.DataFrame({"Exam": ids, "Density": [_both(s.density) for s in sample.studies],
                                   "Boxes": [len(s.boxes) for s in sample.studies]}),
                     hide_index=True, height=360)


def _context_strip(study: vindr.Study) -> None:
    chips = [f'<span class="pl-chip pl-mono"><b>{theme.esc(study.exam_id)}</b></span>',
             theme.chip("Source", strong=vindr.SOURCE, title="Local sample under the dataset's restricted license")]
    if study.age is not None:
        chips.append(theme.chip("Age", strong=str(study.age), title="Source: image metadata"))
    chips.append(theme.chip("Density", strong=_both(study.density), title="Recorded by the dataset's readers"))
    chips.append(theme.chip("BI-RADS as recorded", strong=_both(study.birads),
                            title="Recorded by the dataset's readers. Not a Polare assessment and not an outcome."))
    st.html(theme.row(*chips))


def render_reading() -> None:
    sample = _sample()
    if sample is None:
        return
    ids = sample.ids()
    if st.session_state.get("vindr_exam") not in ids:
        st.session_state.vindr_exam = ids[0]
    _worklist(sample)
    study = sample.study(st.session_state.vindr_exam)

    _context_strip(study)
    c1, c2 = st.columns([2.2, 6.8], vertical_alignment="center")
    show_boxes = c1.toggle("VinDr-Mammo annotations", key="vindr_boxes", help=vindr.ANNOTATION_HELP)
    if show_boxes:
        c2.html(viewer.reference_legend_html(vindr.SOURCE))
    try:
        uris = {panel: state.vindr_view_uri(study.exam_id, *panel) for panel in vindr.PANELS}
        boxes = state.vindr_boxes(study.exam_id) if show_boxes else None
    except vindr.SampleError as error:
        st.html(theme.card(theme.esc(str(error)), "note"))
        theme.footer(vindr.FOOTER)
        return
    st.plotly_chart(viewer.exam_figure(uris, pd.DataFrame(), {}, False, False, None,
                                       image_label=vindr.IMAGE_LABEL, reference=boxes),
                    config=theme.PLOT_CONFIG, key="vindr_viewer")
    if show_boxes and not study.boxes:
        st.html(theme.card("No localized finding is annotated on this exam.", "note"))

    left, right = st.columns([3, 2])
    with left:
        _report(study, "Report")
    with right:
        theme.heading("AI marks on this exam (0)")
        st.html(theme.card(theme.esc(vindr.NO_MARKS), "note"))
        theme.heading("For this exam")
        _unavailable()
    theme.footer(vindr.FOOTER)


# ---------------------------------------------------------------- data curation

def _flow(counts: dict) -> None:
    st.html('<div class="pl-flow">' + "".join(
        f'<div class="step"><div class="n">{theme.esc(n)}</div><div class="t">{theme.esc(t)}</div>'
        f'<div class="d">{theme.esc(d)}</div></div>' for n, t, d in vindr.flow(counts)) + "</div>")


def _record(study: vindr.Study) -> None:
    left, right = st.columns(2)
    with left:
        _report(study, "Source text")
    with right:
        theme.heading("What the dataset records")
        pairs = [("Source", vindr.SOURCE), ("Views", ", ".join(f"{lat} {view}" for lat, view in vindr.PANELS)),
                 ("Recorded age", "not recorded" if study.age is None else str(study.age)),
                 ("Density", _both(study.density)), ("BI-RADS as recorded", _both(study.birads))]
        pairs += [(f"Annotations, {SIDE_NAME[side]}", _annotation_text(study, side)) for side in ("R", "L")]
        st.html(theme.card(_kv(pairs), "note", "Recorded by the dataset's readers. Polare adds nothing to it."))
        st.html(theme.card(_kv([("12-month outcome", "Unavailable"), ("Pathology", "Unavailable"),
                                ("Model performance", "Unavailable"), ("Stored AI marks", "None: no model was run")]),
                           "note", "Never inferred from a BI-RADS category or from agreement with a reference box"))
        _unavailable()


def render_curation() -> None:
    sample = _sample()
    if sample is None:
        return
    theme.title("Data curation", vindr.CURATION_SUB)
    _flow(sample.counts())
    theme.heading("Follow one exam")
    ids = sample.ids()
    exam_id = st.columns([1, 3])[0].selectbox("Exam", ids, key="vindr_record_exam", label_visibility="collapsed")
    _record(sample.study(exam_id))
    theme.footer(vindr.FOOTER)
