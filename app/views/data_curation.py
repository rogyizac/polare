"""Data curation: how a logged AI inference becomes a ledger row with a known outcome."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import state
import theme
from polare.agent import llm
from polare.agent.curation import extract_report_llm
from polare.data.models import label
from views import vindr_sample

KINDS = {
    "Cancer found at screening": lambda e, benign: e[(e.status == "matured") & (e.detection_mode == "screen_detected")],
    "Interval cancer": lambda e, benign: e[(e.status == "matured") & (e.detection_mode == "interval")],
    "Benign biopsy": lambda e, benign: e[(e.status == "matured") & e.exam_id.isin(benign) & ~e.cancer.eq(True)],
    "Negative": lambda e, benign: e[(e.status == "matured") & e.cancer.eq(False) & ~e.exam_id.isin(benign)],
    "Awaiting outcome": lambda e, benign: e[e.status == "awaiting_outcome"],
    "Unread": lambda e, benign: e[e.status == "unread"],
}
STATUS_TEXT = {"matured": "12-month outcome known", "awaiting_outcome": "Reported, follow-up still open",
               "unread": "On the worklist, not reported yet"}


def _kv(pairs: list[tuple[str, str]]) -> str:
    cells = "".join(f'<div class="k">{theme.esc(k)}</div><div class="v">{theme.esc(v)}</div>' for k, v in pairs)
    return f'<div class="pl-kv">{cells}</div>'


def _flow(c: dict) -> None:
    steps = [
        ("1 · Inference log", f"{c['inferences']:,} inferences", "Each model's score, regions and finding types are stored the day the exam is run."),
        ("2 · Report structured", f"{c['reports']:,} reports", "The agent reads the free-text report: density, history, implants, findings, BI-RADS as written."),
        ("3 · Pathology linked", f"{c['pathology']:,} results", "Each pathology report is attached to the screening exam it follows."),
        ("4 · Outcome matures", f"{c['matured']:,} exams", f"After 12 months the exam counts. {c['awaiting']:,} are still waiting, {c['unread']:,} are unread."),
        ("5 · Marks scored", f"{c['cancers']:,} cancers", "Every stored mark is labeled as on a cancer or not, and feeds the model profiles."),
    ]
    st.html('<div class="pl-flow">' + "".join(
        f'<div class="step"><div class="n">{theme.esc(n)}</div><div class="t">{theme.esc(t)}</div>'
        f'<div class="d">{theme.esc(d)}</div></div>' for n, t, d in steps) + "</div>")


def _record(p, exam_id: str) -> None:
    L, w = p.ledger, p.world
    row = L.exam(exam_id)
    status = row["status"]
    report = w.reports.loc[w.reports.exam_id == exam_id, "text"]
    links = L.pathology[L.pathology.exam_id == exam_id]
    left, right = st.columns(2)
    with left:
        theme.heading("Source text")
        if status == "unread":
            st.html(theme.card("No report yet: this exam is still on the worklist. Density and history below are "
                               "carried forward from the patient's last report.", "note"))
        else:
            st.html(f'<pre class="pl-pre">{theme.esc(report.iloc[0])}</pre>')
        for r in links.itertuples():
            st.html(f'<pre class="pl-pre">{theme.esc(r.text)}</pre>')
        if status != "unread" and llm.is_configured() and st.button("Read this report with the LLM"):
            out = extract_report_llm(exam_id, report.iloc[0])
            st.json(out.model_dump(mode="json"))
    with right:
        theme.heading("What the agent recorded")
        ctx = L.context(exam_id)
        st.html(theme.card(_kv([("Status", STATUS_TEXT[status]), ("Exam date", str(pd.Timestamp(row["exam_date"]).date())),
                                ("BI-RADS as written", "–" if pd.isna(row["assessment"]) else str(int(row["assessment"]))),
                                ("Findings in report", "; ".join(
                                    f"{f['finding_type'].replace('_', ' ')}, {f['laterality']}, {f.get('quadrant') or ''}"
                                    for f in (row["findings"] if isinstance(row["findings"], list) else [])) or "none")]),
                           "note", f"Extracted by {theme.esc(row.get('extracted_by') or 'rules')}"))
        if status == "matured":
            if row["cancer"] is True:
                outcome = [("12-month outcome", "Cancer"), ("Found", str(row["detection_mode"]).replace("_", " ")),
                           ("Lesion", f"{str(row['ca_type']).replace('_', ' ')}, {row['ca_laterality']}, {row['ca_quadrant']}"),
                           ("Histology", str(row["histology"])), ("Days to diagnosis", str(int(row["days_to_diagnosis"])))]
            else:
                outcome = [("12-month outcome", "No cancer"),
                           ("Pathology", "benign biopsy" if len(links) else "none on record")]
            st.html(theme.card(_kv(outcome), "note", "Truth is pathology within 12 months, not the read"))
        st.html(theme.row(*[theme.chip(prm.label, strong=ctx.attributes[prm.key], title=f"Source: {ctx.provenance[prm.key]}")
                            for prm in L.parameters]))
        marks = L.marks[L.marks.exam_id == exam_id]
        theme.heading(f"Stored AI marks ({len(marks)})")
        if len(marks):
            st.dataframe(pd.DataFrame({
                "Model": marks.model_id.map(label), "Version": marks.model_version,
                "Type": marks.finding_type.str.replace("_", " "), "View": marks.laterality + " " + marks.view,
                "Score": marks.score, "Other model": marks.agreement.map({"both": "agrees", "only": "silent", "single": "not run"}),
                "On a cancer": marks.hit.map({True: "yes", False: "no"}) if status == "matured" else "pending"}),
                hide_index=True)


def render() -> None:
    if state.vindr_mode():   # local VinDr-Mammo sample: nothing in it enters the ledger
        vindr_sample.render_curation()
        return
    p = state.current()
    L = p.ledger
    theme.title("Data curation", "The ledger builds itself as work happens. Models are logged when an exam is run; "
                                 "the agent structures the report when it is signed; pathology closes the loop "
                                 "12 months later. Nothing dated after today is used.")
    _flow(L.counts())
    theme.heading("Follow one exam through the pipeline")
    kind = st.segmented_control("Kind", list(KINDS), default="Cancer found at screening", key="record_kind",
                                label_visibility="collapsed") or "Cancer found at screening"
    benign = set(L.pathology.loc[~L.pathology.malignant.astype(bool), "exam_id"])
    pool = KINDS[kind](L.exams, benign).sort_values("exam_date", ascending=False).exam_id.head(200).tolist()
    if not pool:
        st.html(theme.card("No exams of this kind on this date.", "note"))
        return
    exam_id = st.columns([1, 3])[0].selectbox("Exam", pool, key=f"record_exam_{kind}", label_visibility="collapsed")
    _record(p, exam_id)
    theme.footer()
