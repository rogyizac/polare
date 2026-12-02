"""The local VinDr-Mammo sample in the Reading room and Data curation pages (opt-in data source).

These exams have images, reader annotations and a synthetic report derived from them. They have
no pathology, no follow-up and no model output, so both pages show those as unavailable and never
read a recorded BI-RADS category or a reference box as an outcome or as model performance.

To tell Polare's story on a real image, the Reading room can also draw simulated AI marks
(data/vindr_marks.py) and run the Polare check on them. Every line and count then comes from the
synthetic cohort's history, and the page says so: the marks are labeled simulated, the reference
boxes keep their own toggle, shape and color, and nothing about this exam is counted.
The UI only lays this out: the data, the report text and the wording come from the data and agent layers.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import cases
import state
import theme
import viewer
from polare.agent.similar import CANCERS, MARKS
from polare.data import vindr
from polare.data import vindr_marks as sim
from polare.data.models import label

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


def _simulated_chip() -> str:
    return theme.chip("Simulated", title=sim.MARK_NOTE)


def _mark_cards(brief, marks: pd.DataFrame, show_polare: bool, density: str) -> None:
    """One card per simulated mark: what it is, then Polare's line with the counts behind "Why"."""
    by_key = {(c.model_id, c.mark_id): c for c in brief.cards}
    order = [(c.model_id, c.mark_id) for c in brief.cards]
    for m in sorted(marks.itertuples(), key=lambda m: order.index((m.model_id, m.mark_id))):
        card = by_key[(m.model_id, m.mark_id)]
        level = card.trust_level.value
        kind = "Grad-CAM hot spot" if m.finding_type == "unknown" else m.finding_type.replace("_", " ").capitalize()
        head = (f'<span class="pl-dot" style="background:{theme.MODEL_COLORS[m.model_id]}"></span> '
                f'<b>{theme.esc(label(m.model_id))}</b> <span class="pl-muted">{theme.esc(m.model_version)}</span> '
                f'&nbsp;{theme.esc(kind)} · {m.laterality} {m.view} · score {m.score:.0f} &nbsp;{_simulated_chip()}')
        if not show_polare:
            st.html(theme.card(head, "note"))
            continue
        body = (f'{head} &nbsp; {theme.star(level, 13)} <b>{theme.TRUST_LABEL[level]}</b>'
                f'{theme.line(card.line or card.message)}{theme.why(card.why)}')
        with st.container(gap=None):
            st.html(theme.card(body, level))
            cases.button(card.model_id, MARKS, card.group, card.line, exam_density=density,
                         key=f"vindr_{brief.exam_id}_{card.model_id}_{card.mark_id}", note=sim.PAST_CASES_NOTE)


def _exam_notes(brief, density: str) -> None:
    """What Polare would add for the exam as a whole, from the synthetic cohort's history."""
    st.html(theme.card(theme.line(brief.summary), "note", "Simulated marks, read against the synthetic cohort"))
    for text in brief.adjudication:
        st.html(theme.card(theme.line(text), "note"))
    if brief.blind_spots:
        theme.heading("What the AI may miss here")
    for i, b in enumerate(brief.blind_spots):
        with st.container(gap=None):
            st.html(theme.card(theme.note(b.line or b.text) + theme.why(b.why), "moderate"))
            cases.button(b.model_id, CANCERS, b.group, b.line, exam_density=density,
                         key=f"vindr_{brief.exam_id}_{b.model_id}_miss{i}", note=sim.PAST_CASES_NOTE)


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
    c1, c2, c3 = st.columns([2.1, 2.0, 4.9], vertical_alignment="center")
    show_boxes = c1.toggle("VinDr-Mammo annotations", key="vindr_boxes", help=vindr.ANNOTATION_HELP)
    show_ai = c2.toggle("Simulated AI outputs", key="vindr_ai", help=sim.NOTICE.why[0].text)
    show_polare = c3.toggle("Polare check", key="vindr_polare", disabled=not show_ai,
                            help=sim.NOTICE.why[1].text) and show_ai
    legend = [viewer.reference_legend_html(vindr.SOURCE)] if show_boxes else []
    if show_ai:
        legend.append(viewer.legend_html(show_polare, simulated=True))
    if legend:
        st.html("".join(legend))
    try:
        uris = {panel: state.vindr_view_uri(study.exam_id, *panel) for panel in vindr.PANELS}
        boxes = state.vindr_boxes(study.exam_id) if show_boxes else None
        brief, marks = state.vindr_assist(state.current(), study.exam_id) if show_ai else (None, pd.DataFrame())
    except vindr.SampleError as error:
        st.html(theme.card(theme.esc(str(error)), "note"))
        theme.footer(vindr.FOOTER)
        return
    if show_ai:
        st.html(theme.card(f'{_simulated_chip()}{theme.line(sim.NOTICE.line)}{theme.why(sim.NOTICE.why)}', "moderate"))
    cards = {(c.model_id, c.mark_id): c for c in brief.cards} if brief else {}
    st.plotly_chart(viewer.exam_figure(uris, marks, cards, show_ai, show_polare, None,
                                       image_label=vindr.IMAGE_LABEL, reference=boxes, mark_note=sim.MARK_NOTE),
                    config=theme.PLOT_CONFIG, key="vindr_viewer")
    if show_boxes and not study.boxes:
        st.html(theme.card("No localized finding is annotated on this exam.", "note"))

    density = next(iter({d for d in study.density.values() if d}), "unknown")
    left, right = st.columns([3, 2])
    with left:
        if show_ai:
            theme.heading(f"Simulated AI marks on this exam ({len(marks)})")
            if marks.empty:
                st.html(theme.card("Neither simulated model left a mark on this exam.", "note"))
            else:
                _mark_cards(brief, marks, show_polare, density)
        else:
            theme.heading("AI marks on this exam (0)")
            st.html(theme.card(theme.esc(sim.OFF_HINT), "note"))
        _report(study, "Report")
    with right:
        theme.heading("For this exam")
        if show_polare:
            _exam_notes(brief, density)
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
