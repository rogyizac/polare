"""Past cases behind a line: where the model failed and where it did not.

Every line Polare shows rests on past exams with a known outcome. `button()` puts a quiet link
under a card; it opens a dialog with those exams in two piles (failed, held up), the counts for
each breast density, and a density filter that narrows both the counts and the examples.
The UI only lays this out: the cases, the counts and the wording come from agent/similar.py.
"""

from __future__ import annotations

import streamlit as st

import state
import theme
from polare.agent.similar import MARKS
from polare.contracts import CaseExample, SimilarCases
from polare.data import standin
from polare.data.models import get_model

ALL = "All"
PER_ROW = 3


def button(model_id: str, kind: str, group: dict | None, line: str, key: str, exam_density: str | None = None,
           note: str = "") -> None:
    """A link under a card that opens the past cases behind its line. Nothing if the line has none.
    `note` is shown in the dialog when the exam on screen is not part of that history."""
    if group is None:
        return
    if st.button("See similar cases", key=f"similar_{key}", type="tertiary"):
        _dialog(model_id, kind, group, line, key, exam_density, note)


def _tiles(everything: SimilarCases, choice: str, exam_density: str | None) -> None:
    """One tile for all densities and one per density; the chosen one is outlined."""
    held = "on a cancer" if everything.kind == MARKS else "marked"

    def tile(label: str, k: int, n: int, plain: str) -> tuple[str, str, str]:
        return label, f"{k} of {n:,}", " · ".join(filter(None, [held, plain]))

    items = [tile("All densities", everything.k, everything.n, everything.plain)]
    for d in everything.by_density:
        here = " (this exam)" if d.density == exam_density else ""
        items.append(tile(f"Density {d.density}{here}", d.k, d.n, d.plain))
    names = [ALL] + [d.density for d in everything.by_density]
    theme.stats(items, on=names.index(choice) if choice in names else None)


def _caption(ex: CaseExample, real: bool = False) -> str:
    """`real` = the picture is a stand-in, so the caption says its mark is simulated."""
    tag = " · simulated" if real and ex.marks else ""
    return (f'<div class="pl-cap"><b>{theme.esc(ex.caption)}{tag}</b><br>{theme.esc(ex.outcome)}<br>'
            f'<span class="pl-mono">{theme.esc(ex.exam_id)}</span> · {ex.exam_date:%b %Y} · age {ex.age} · '
            f'density {theme.esc(ex.density)}</div>')


def _pile(column, title: str, total: int, examples: list[CaseExample], pictures: list[bytes], real: bool) -> None:
    with column:
        theme.heading(f"{title} ({total:,})")
        if not examples:
            st.html(theme.card("No past case in this pile.", "note"))
            return
        grid = st.columns(PER_ROW)
        for i, (ex, picture) in enumerate(zip(examples, pictures)):
            with grid[i % PER_ROW]:
                st.image(picture, width="stretch")
                st.html(_caption(ex, real))
        if total > len(examples):
            st.html(f'<div class="pl-muted">The {len(examples)} most recent are shown, one per exam.</div>')


@st.dialog("Similar past cases", width="large")
def _dialog(model_id: str, kind: str, group: dict, line: str, key: str, exam_density: str | None,
            note: str = "") -> None:
    p, spec = state.current(), get_model(model_id)
    everything = state.similar(p, model_id, kind, group)
    names = [ALL] + [d.density for d in everything.by_density]
    st.html(theme.line(line) + '<div class="pl-muted" style="margin-top:4px">Past exams at this site with a known '
            '12-month outcome. Counts are also given for each breast density.</div>'
            + (f'<div class="pl-muted" style="margin-top:4px"><b>{theme.esc(note)}</b></div>' if note else ""))
    choice = st.segmented_control("Breast density", names, default=ALL, key=f"density_{key}") or ALL
    cases = everything if choice == ALL else state.similar(p, model_id, kind, group, density=choice)
    _tiles(everything, choice, exam_density)

    where = "" if choice == ALL else f" at density {choice}"
    st.html(f'<div class="pl-sub" style="margin:10px 0 0">{theme.esc(cases.summary)}{where}.</div>')
    real = state.paired()   # each past case is shown on a real view that stands in for it
    color, tag = theme.MODEL_COLORS[model_id], ", simulated" if real else ""
    mark = (theme.chip(f"{spec.label} mark{tag}", ring=color) if spec.reports_finding_type
            else theme.chip(f"{spec.label} hot spot (Grad-CAM{tag})", dot=color))
    area = "Cancer of the synthetic record, placed on the image" if real else \
        "Cancer area reported by pathology (approximate)"
    st.html(theme.row(mark, theme.chip(area, ring=theme.STATUS["critical"])))
    pictures = state.thumbs(cases.failed + cases.held, model_id)   # one gallery: no picture twice if avoidable
    left, right = st.columns(2)
    _pile(left, cases.failed_label, cases.n_failed, cases.failed, pictures[:len(cases.failed)], real)
    _pile(right, cases.held_label, cases.n_held, cases.held, pictures[len(cases.failed):], real)
    theme.footer(standin.FOOTER if real else None)
