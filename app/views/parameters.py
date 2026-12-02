"""Parameters: grow the data model without code. A new parameter becomes a column on every
exam and a row in every model's subgroup table, so a hidden weakness can surface."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import charts
import state
import theme
from polare.agent.profile import describe
from polare.contracts import Parameter, ParameterSource
from polare.data import parameters as P
from polare.data.models import get_model, label
from views import vindr_sample

SOURCES = {ParameterSource.ICD10: "ICD-10 diagnosis codes", ParameterSource.CPT: "CPT procedure codes",
           ParameterSource.REPORT: "Phrases in the report"}
SOURCE_LABEL = {ParameterSource.EXAM: "Acquisition record", ParameterSource.REPORT: "Report",
                ParameterSource.ICD10: "ICD-10", ParameterSource.CPT: "CPT"}


def _registered(p) -> None:
    ex = p.ledger.exams
    rows = []
    for prm in p.ledger.parameters:
        counts = ex[prm.key].value_counts()
        if set(counts.index) <= {"yes", "no", "unknown"}:
            share = f"{counts.get('yes', 0) / len(ex):.1%} of exams"
        else:
            share = ", ".join(f"{v} {c / len(ex):.0%}" for v, c in counts.head(4).items())
        definition = ", ".join(prm.codes or prm.phrases) or prm.description
        rows.append({"Parameter": prm.label, "Source": SOURCE_LABEL[prm.source], "Definition": definition,
                     "In the record": share, "Kind": "core" if prm.builtin else "added here"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def _prefill() -> None:
    choice = st.session_state.get("np_suggestion")
    s = next((x for x in P.SUGGESTED_PARAMETERS if x.label == choice), None)
    if s:
        st.session_state.np_label = s.label
        st.session_state.np_source = s.source
        st.session_state.np_definition = ", ".join(s.codes or s.phrases)
        st.session_state.np_why = s.rationale


def _form(existing: set[str]) -> None:
    open_suggestions = [s.label for s in P.SUGGESTED_PARAMETERS if s.key not in existing]
    st.selectbox("Start from a suggestion", open_suggestions, index=None, key="np_suggestion", on_change=_prefill,
                 placeholder="Or define your own below")
    with st.form("new_parameter", border=False):
        c1, c2 = st.columns(2)
        name = c1.text_input("Name", key="np_label", placeholder="Hidradenitis suppurativa")
        source = c2.selectbox("Where to look", list(SOURCES), format_func=SOURCES.get, key="np_source")
        definition = st.text_input("Codes or phrases, comma separated", key="np_definition",
                                   placeholder="L73.2   ·   19081, 19083   ·   biopsy marker")
        why = st.text_input("Why it might matter (optional)", key="np_why")
        if st.form_submit_button("Preview"):
            items = [x.strip() for x in definition.split(",") if x.strip()]
            if not name or not items:
                st.warning("Give the parameter a name and at least one code or phrase.")
            elif P.make_key(name) in existing:
                st.warning("A parameter with this name already exists.")
            else:
                is_text = source == ParameterSource.REPORT
                st.session_state.np_preview = Parameter(
                    key=P.make_key(name), label=name, source=source, rationale=why,
                    codes=[] if is_text else [i.upper() for i in items], phrases=items if is_text else [],
                    description=f"{SOURCES[source]}: {', '.join(items)} on or before the exam.")


def _findings(p, prm: Parameter, added: bool = True) -> None:
    ex = p.ledger.exams
    n_yes, n_matured = int((ex[prm.key] == "yes").sum()), int(((ex[prm.key] == "yes") & (ex.status == "matured")).sum())
    theme.stats([("Exams with this parameter", f"{n_yes:,}", f"{n_yes / len(ex):.1%} of all exams"),
                 ("With a 12-month outcome", f"{n_matured:,}", "usable for evaluation today")])
    any_finding = False
    for m in p.world.models:
        rows = [r for r in p.evaluator.scan(m.model_id) if r.parameter == prm.key]
        found = [r for r in rows if r.verdict in ("strength", "weakness")]
        theme.heading(label(m.model_id))
        if found:
            any_finding = True
            st.html("".join(theme.card(
                f'<b>{"Weakness" if r.verdict == "weakness" else "Strength"}.</b> '
                + theme.esc(describe(get_model(m.model_id), r, p.ledger.parameters)), "moderate",
                f"{charts.METRIC_LABEL[r.metric]} · q = {r.q_value:.4f}") for r in found))
        elif any(r.verdict == "neutral" for r in rows):
            st.html(theme.card("Tested: no reliable difference from other exams.", "note"))
        else:
            st.html(theme.card("Too few exams with a known outcome to test yet. The parameter is recorded from "
                               "now on, and the answer will come as outcomes mature.", "note"))
        with st.expander(f"All tests for {label(m.model_id)}"):
            st.dataframe(pd.DataFrame([{
                "Measure": charts.METRIC_LABEL[r.metric], "Finding type": (r.finding_type or "all").replace("_", " "),
                "With": round(r.rate, 4), "n": r.n, "Without": round(r.rest_rate, 4), "q": r.q_value,
                "Verdict": r.verdict} for r in rows]), hide_index=True)
    if any_finding:
        st.html('<div class="pl-muted">' + ("These now appear in the model profiles and change how matching marks "
                                            "are scored in the reading room." if added else
                                            "Add the parameter to bring these into the model profiles and into "
                                            "how matching marks are scored in the reading room.") + "</div>")


def render() -> None:
    p = state.current()
    theme.title("Parameters", "The dimensions every model is evaluated on. Add one from diagnosis codes, procedure "
                              "codes or report phrases; Polare fills it for every exam using only what was on "
                              "record at the time, then re-runs the subgroup evaluation.")
    vindr_sample.banner()
    theme.heading(f"In the data model ({len(p.ledger.parameters)})")
    _registered(p)
    custom = P.load_custom(state.DATA_DIR)
    if custom:
        cols = st.columns(min(len(custom), 4))
        for i, prm in enumerate(custom):
            if cols[i % len(cols)].button(f"Remove {prm.label}", key=f"rm_{prm.key}"):
                P.save_custom(state.DATA_DIR, [c for c in custom if c.key != prm.key])
                st.rerun()

    theme.heading("Add a parameter")
    _form({prm.key for prm in p.ledger.parameters})
    preview: Parameter | None = st.session_state.get("np_preview")
    if preview:
        theme.heading(f"Preview: {preview.label}")
        with st.spinner("Filling the parameter and re-running the evaluation…"):
            trial = state.current(extra=[preview])
        _findings(trial, preview, added=False)
        c1, c2, _ = st.columns([1.3, 1, 5])
        if c1.button("Add to the data model", type="primary"):
            P.save_custom(state.DATA_DIR, custom + [preview])
            st.session_state.np_preview = None
            st.session_state.np_added = preview.key
            st.rerun()
        if c2.button("Discard"):
            st.session_state.np_preview = None
            st.rerun()
    added = st.session_state.get("np_added")
    prm = next((c for c in custom if c.key == added), None)
    if prm and not preview:
        theme.heading(f"Added: {prm.label}")
        _findings(p, prm)
    theme.footer()
