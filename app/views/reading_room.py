"""Reading room: read first, then choose how much AI to see.

Flow: the exam opens with no AI. "AI outputs" shows what each model marked.
"Polare check" adds a star to every mark: bright where that model's marks have held
up in this context, dim where they have not. Each star carries one plain line (on hover
and on the mark's card); the counts behind it open under "Why", and "See similar cases"
opens the past exams those counts come from. If the AI is hidden but a mark is in a
setting where the model has been highly reliable, a quiet nudge suggests opening it.

One dataset: when the local VinDr-Mammo sample is on this machine, each exam on the reading
list shows a real image that stands in for its synthetic record (data/standin.py). The image
says so, the marks are labeled simulated, and they are moved to sit inside the real breast.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import cases
import state
import theme
import viewer
from polare.agent.similar import CANCERS, MARKS
from polare.data import standin
from polare.data.models import get_model, label
from views import vindr_sample

CONTEXT_CHIPS = [("density", "Density"), ("has_prior", "Prior"), ("implants", "Implants"),
                 ("post_surgical", "Post-surgical change"), ("family_history", "Family history"),
                 ("personal_history", "Personal history"), ("scanner", "Scanner")]


def _select(exam_id: str) -> None:
    st.session_state.exam_id = exam_id
    st.session_state.show_ai = False
    st.session_state.show_polare = False


def _on_guided(cases: dict[str, str]) -> None:
    choice = st.session_state.get("guided")
    if choice in cases:
        _select(cases[choice])


def _on_row(wl: pd.DataFrame) -> None:
    rows = st.session_state.get("worklist_table", {}).get("selection", {}).get("rows", [])
    if rows:
        _select(wl.exam_id.iloc[rows[0]])
        st.session_state.guided = None


def _sidebar(p, wl: pd.DataFrame) -> None:
    with st.sidebar:
        theme.heading("Worklist")
        st.html(f'<div class="pl-muted">{len(wl)} unread screening exams · as of {p.ledger.as_of.date()}</div>')
        cases = state.guided_cases(state.as_of(), state.params_json())
        st.selectbox("Guided cases", list(cases), index=None, key="guided", placeholder="Pick a teaching case",
                     on_change=_on_guided, args=(cases,))
        table = pd.DataFrame({"Exam": wl.exam_id, "Date": wl.exam_date.dt.strftime("%b %d"), "Age": wl.age,
                              "Density": wl.density.replace("unknown", "–")})
        st.dataframe(table, hide_index=True, height=360, on_select=lambda: _on_row(wl), selection_mode="single-row",
                     key="worklist_table")
        theme.heading("Presenter tools")
        st.toggle("Reveal 12-month outcome", key="reveal",
                  help="Demo only. Shows the simulator's answer key for this exam.")


def _context_strip(p, exam_id: str) -> None:
    row, ctx = p.ledger.exam(exam_id), p.ledger.context(exam_id)
    chips = [f'<span class="pl-chip pl-mono"><b>{theme.esc(exam_id)}</b></span>',
             theme.chip("Screening", strong=str(pd.Timestamp(row["exam_date"]).date())),
             theme.chip("Age", strong=str(row["age"]))]
    for key, name in CONTEXT_CHIPS:
        value = ctx.attributes.get(key, "unknown")
        if key in ("implants", "post_surgical", "family_history", "personal_history") and value != "yes":
            continue   # only show what is present
        shown = {"has_prior": {"yes": "available", "no": "none"}}.get(key, {}).get(value, value.replace("_", " "))
        chips.append(theme.chip(name, strong="" if value == "yes" and key != "has_prior" else shown,
                                title=f"Source: {ctx.provenance.get(key, '')}"))
    for prm in p.ledger.parameters:   # custom parameters that apply to this patient
        if not prm.builtin and ctx.attributes.get(prm.key) == "yes":
            chips.append(theme.chip(prm.label, title=f"Source: {ctx.provenance.get(prm.key, '')}"))
    if state.real_image(exam_id):
        chips.append(theme.chip("Image", strong="VinDr-Mammo stand-in", title=standin.ABOUT))
    st.html(theme.row(*chips))


def _open_ai() -> None:
    st.session_state.show_ai = True
    st.session_state.show_polare = True


def _nudge(brief) -> None:
    left, right = st.columns([5, 1], vertical_alignment="center")
    left.html(f'<div class="pl-nudge">{theme.star("high", 18)}<div><b>{theme.esc(brief.nudge)}</b> '
              f'Worth a look at the AI output.</div></div>')
    right.button("Show AI outputs", width="stretch", on_click=_open_ai)


def _mark_cards(p, brief, marks: pd.DataFrame, show_polare: bool, density: str, real: bool = False) -> None:
    """`real` = the image is a stand-in: every card then says its mark is simulated."""
    by_key = {(c.model_id, c.mark_id): c for c in brief.cards}
    order = [(c.model_id, c.mark_id) for c in brief.cards]
    rows = sorted(marks.itertuples(), key=lambda m: order.index((m.model_id, m.mark_id)))
    for m in rows:
        card = by_key[(m.model_id, m.mark_id)]
        level = card.trust_level.value
        color = theme.MODEL_COLORS[m.model_id]
        kind = "Grad-CAM hot spot" if m.finding_type == "unknown" else m.finding_type.replace("_", " ").capitalize()
        head = (f'<span class="pl-dot" style="background:{color}"></span> <b>{theme.esc(label(m.model_id))}</b> '
                f'<span class="pl-muted">{theme.esc(m.model_version)}</span> &nbsp;{theme.esc(kind)} · '
                f'{m.laterality} {m.view} · score {m.score:.0f}'
                + (f' &nbsp;{theme.chip("Simulated", title=standin.MARK_NOTE)}' if real else ""))
        if not show_polare:
            st.html(theme.card(head, "note"))
            continue
        said = card.message if card.generated_by != "rules" else ""   # the LLM's wording sits under "Why"
        body = (f'{head} &nbsp; {theme.star(level, 13)} <b>{theme.TRUST_LABEL[level]}</b>'
                f'{theme.line(card.line or card.message)}{theme.why(card.why, said)}')
        with st.container(gap=None):
            st.html(theme.card(body, level))
            cases.button(card.model_id, MARKS, card.group, card.line, exam_density=density,
                         key=f"{brief.exam_id}_{card.model_id}_{card.mark_id}",
                         note=standin.PAST_CASES_NOTE if real else "")


def _exam_notes(brief, show_polare: bool, density: str, real: bool = False) -> None:
    if not show_polare:
        st.html(theme.card('Turn on <b>Polare check</b> to see how each model has performed on marks like these, '
                           'at this site, against 12-month outcomes.', "note"))
        return
    worded = "" if brief.generated_by == "rules" else f"Worded by {theme.esc(brief.generated_by)}"
    st.html(theme.card(theme.line(brief.summary), "note", worded))
    for text in brief.adjudication:
        st.html(theme.card(theme.line(text), "note"))
    if brief.blind_spots:
        theme.heading("What the AI may miss here")
    for i, b in enumerate(brief.blind_spots):
        with st.container(gap=None):
            st.html(theme.card(theme.note(b.line or b.text) + theme.why(b.why), "moderate"))
            cases.button(b.model_id, CANCERS, b.group, b.line, exam_density=density,
                         key=f"{brief.exam_id}_{b.model_id}_miss{i}",
                         note=standin.PAST_CASES_NOTE if real else "")


def _reveal(p, exam_id: str) -> dict | None:
    truth = state.world().sim_truth().get(exam_id, {})
    if truth.get("cancer"):
        text = (f"Cancer within 12 months: {truth['finding_type'].replace('_', ' ')}, "
                f"{'left' if truth['laterality'] == 'L' else 'right'} breast, "
                f"{truth['detection_mode'].replace('_', ' ')}.")
    else:
        text = "No cancer within 12 months."
    owner = " It belongs to the synthetic record, not to the person in the image." if state.real_image(exam_id) else ""
    st.html(theme.card(f"<b>Simulated answer key.</b> {theme.esc(text)} The pipeline never sees this.{owner}", "note"))
    return truth


def render() -> None:
    if state.vindr_mode():   # local VinDr-Mammo sample: real images, no outcomes, no model output
        vindr_sample.render_reading()
        return
    p = state.current()
    wl = state.worklist(p)
    if wl.empty:
        st.info("No unread exams on this date.")
        return
    if st.session_state.get("exam_id") not in set(wl.exam_id):
        _select(wl.exam_id.iloc[0])
    _sidebar(p, wl)
    exam_id = st.session_state.exam_id
    brief = state.brief(p, exam_id)
    marks = p.ledger.marks[p.ledger.marks.exam_id == exam_id]

    _context_strip(p, exam_id)
    c1, c2, c3 = st.columns([1.2, 1.5, 6.3], vertical_alignment="center")
    show_ai = c1.toggle("AI outputs", key="show_ai")
    show_polare = c2.toggle("Polare check", key="show_polare", disabled=not show_ai,
                            help="How far each mark can be relied on, from this site's outcome history.") and show_ai
    real = state.real_image(exam_id)   # a real image stands in for this synthetic record
    if show_ai:
        c3.html(viewer.legend_html(show_polare, simulated=real))
    if not show_ai and brief.nudge:
        _nudge(brief)

    truth = _reveal(p, exam_id) if st.session_state.get("reveal") else None
    if truth and real:
        truth = {**truth, "xy": state.cancer_points(exam_id)}
    uris = {panel: state.view_uri(exam_id, *panel) for panel in state.PANELS}
    cards = {(c.model_id, c.mark_id): c for c in brief.cards}
    figure = viewer.exam_figure(uris, state.on_image(exam_id, marks), cards, show_ai, show_polare, truth,
                                image_label=standin.IMAGE_LABEL if real else "SYNTHETIC IMAGE",
                                mark_note=standin.MARK_NOTE if real else "")
    st.plotly_chart(figure, config=theme.PLOT_CONFIG, key="viewer")

    if show_ai:
        ran = p.world.ai_exams[p.world.ai_exams.exam_id == exam_id]
        density = p.ledger.context(exam_id).attributes.get("density", "unknown")
        left, right = st.columns([3, 2])
        with left:
            theme.heading(f"AI marks on this exam ({len(marks)})")
            if marks.empty:
                models = ", ".join(f"{get_model(m).label} {v}" for m, v in zip(ran.model_id, ran.model_version))
                st.html(theme.card(f"No marks from {theme.esc(models)}.", "note"))
            else:
                _mark_cards(p, brief, marks, show_polare, density, real)
        with right:
            theme.heading("For this exam")
            _exam_notes(brief, show_polare, density, real)
    theme.footer(standin.FOOTER if real else None)
