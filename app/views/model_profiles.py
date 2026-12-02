"""Model profiles: where each model is strong, where it is weak, and what is still unknown."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import cases
import charts
import state
import theme
from polare.agent.evaluation import TYPES
from polare.agent.similar import kind_of
from polare.data.models import get_model, label
from views import vindr_sample

STATUS_CHIP = {"confirmed": ("Confirmed here", "good"), "contradicted": ("Contradicted here", "critical"),
               "not_observed": ("Not seen here so far", None), "untested": ("Not yet testable here", None)}
MARK_ONLY_LABEL = {"score_band": "Score", "agreement": "Other model", "finding_type": "Lesion type"}


def _statement(s, model_id: str, key: str) -> None:
    """One plain line; the counts open under "Why", and the past cases behind them from the link."""
    with st.container(gap=None):
        st.html(theme.card(theme.line(s.line or s.text) + theme.why(s.why), "note"))
        cases.button(model_id, kind_of(s.metric), s.group, s.line, key=f"{model_id}_{key}")


def _statements(items, model_id: str, key: str) -> None:
    if not items:
        st.html(theme.card("None established from local data yet.", "note"))
    for i, s in enumerate(items):
        _statement(s, model_id, f"{key}{i}")


def _by_type(prof, name: str) -> None:
    """Only for a model that names no finding type: kept apart from its strengths and weaknesses."""
    theme.heading(f"What it finds and misses, by finding type ({len(prof.found_by_type)})")
    st.html(f'<div class="pl-muted" style="margin-bottom:8px">The finding type here comes from the report and '
            f'pathology. {theme.esc(name)} names none, so this says what its silence is worth, not what one of its '
            f'marks means.</div>')
    cols = st.columns(2)
    for i, s in enumerate(prof.found_by_type):
        with cols[i % 2]:
            _statement(s, prof.model_id, f"type{i}")


def _prior(s, kb_by_id: dict) -> str:
    text, tone = STATUS_CHIP[s.status]
    chip = theme.chip(text, dot=theme.STATUS[tone]) if tone else theme.chip(text, ring=theme.MUTED)
    local = (f" Here: {s.rate:.0%} against {s.rest_rate:.0%} (n = {s.n:,})."
             if s.rate is not None and s.metric != "false_positive" else
             f" Here: {s.rate:.2f} against {s.rest_rate:.2f} per exam (n = {s.n:,})." if s.rate is not None else
             "" if s.targets else " This subgroup is not in the data model yet: add it on the Parameters page.")
    refs = []
    for ref in s.references:
        e = kb_by_id.get(ref)
        if e:
            url = e.url or (f"https://pubmed.ncbi.nlm.nih.gov/{e.pmid}/" if e.pmid else "")
            name = f"{e.authors.split(',')[0]} et al., {e.journal or ''} {e.year or ''}".strip()
            refs.append(f'<a class="pl-link" href="{theme.esc(url)}" target="_blank">{theme.esc(name)}</a>' if url
                        else theme.esc(name))
    return theme.card(f"{chip}<div style='margin-top:6px'>{theme.esc(s.text)}{theme.esc(local)}</div>", "note",
                      " · ".join(refs))


def _explorer(p, model_id: str) -> None:
    ev, spec = p.evaluator, get_model(model_id)
    metric = st.segmented_control("Measure", list(charts.METRIC_LABEL), format_func=charts.METRIC_LABEL.get,
                                  default="mark_precision", key=f"metric_{model_id}") or "mark_precision"
    typed = metric == "sensitivity" or spec.reports_finding_type
    hint = "True lesion type (from report and pathology)" if metric == "sensitivity" else "Finding type the model named"
    ftype = (st.segmented_control(hint, ["all"] + TYPES, format_func=lambda t: t.replace("_", " ").capitalize(),
                                  default="all", key=f"type_{model_id}_{metric}") or "all") if typed else "all"
    ftype = None if ftype == "all" else ftype

    df = ev.scan_frame(model_id)
    df = df[(df.metric == metric) & (df.finding_type.isna() if ftype is None else df.finding_type == ftype)]
    too_few = int((df.verdict == "insufficient").sum())
    df = df[df.verdict != "insufficient"].copy()
    if df.empty:
        st.html(theme.card("Not enough matured exams in any subgroup yet.", "note"))
        return
    names = {prm.key: prm.label for prm in p.ledger.parameters} | MARK_ONLY_LABEL
    df["label"] = [f"{names.get(r.parameter, r.parameter)}: {str(r.value).replace('_', ' ')}" for r in df.itertuples()]
    overall = {"mark_precision": ev.mark_precision, "sensitivity": ev.sensitivity}.get(metric)
    filt = {"finding_type": ftype} if ftype else {}
    overall_value = overall(model_id, **filt).value if overall else ev.fp_per_exam(model_id, finding_type=ftype).value
    st.plotly_chart(charts.forest(df, metric, overall_value, theme.MODEL_COLORS[model_id]),
                    config=theme.PLOT_CONFIG, key=f"forest_{model_id}_{metric}_{ftype}")
    st.html(f'<div class="pl-muted">Each subgroup is compared with all other exams. A subgroup is colored only if '
            f'the difference survives false-discovery control at 1% and is large enough to matter. '
            f'{too_few} subgroups are too small to test yet.</div>')
    with st.expander("Table view"):
        table = df[["label", "rate", "ci_low", "ci_high", "n", "rest_rate", "rest_n", "q_value", "verdict"]]
        st.dataframe(table.rename(columns={"label": "Subgroup", "rate": "Value", "ci_low": "CI low",
                                           "ci_high": "CI high", "rest_rate": "Everything else",
                                           "rest_n": "n (rest)", "q_value": "q", "verdict": "Verdict"}),
                     hide_index=True)


def _against(p) -> None:
    ev = p.evaluator
    models = [m.model_id for m in p.world.models]
    h2h = ev.head_to_head()
    if h2h.empty or h2h.n.max() == 0:
        st.html(theme.card("No matured cancers yet on exams where both models ran.", "note"))
        return
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(charts.head_to_head(h2h, models), config=theme.PLOT_CONFIG, key="h2h")
        st.html('<div class="pl-muted">Cancers on exams where both models ran. Lesion type comes from the report '
                'and pathology, so it is known even for a model that names no type.</div>')
    with right:
        agree = ev.agreement_table()
        items = []
        both = agree[agree.agreement == "both"]
        if len(both):
            items.append(("Both models flag the area", f"{both.cancers.sum() / both.marks.sum():.0%}",
                          f"of {int(both.marks.sum()):,} marks were on a cancer"))
        for r in agree[agree.agreement == "only"].itertuples():
            items.append((f"Only {label(r.model_id)} flags it", f"{r.precision:.1%}",
                          f"of {r.marks:,} marks were on a cancer"))
        theme.stats(items)
        every = h2h[h2h.finding_type == "all"].iloc[0]
        st.html(theme.card(f"Together the models marked <b>{every['any']:.0%}</b> of these {int(every.n)} cancers. "
                           "Agreement between the models is the strongest single signal in the ledger.", "note"))


def render() -> None:
    p = state.current()
    theme.title("Model profiles", "What each model can be relied on for at this site, measured against 12-month "
                                  "outcomes. Published evidence fills in where local data is still thin, and is "
                                  "checked against local results as they arrive.")
    vindr_sample.banner()
    ids = [m.model_id for m in p.world.models]
    model_id = st.segmented_control("Model", ids, format_func=label, default=ids[0], key="profile_model",
                                    label_visibility="collapsed") or ids[0]
    spec, prof, ev = get_model(model_id), p.profiles[model_id], p.evaluator
    kb_by_id = {e.id: e for e in p.kb}
    color = theme.MODEL_COLORS[model_id]

    st.html(theme.row(
        theme.chip(spec.label, dot=color),
        theme.chip("Commercial" if spec.kind.value == "commercial" else "Open source", strong="placeholder"),
        theme.chip("Localization", strong="marked region" if spec.localization.value == "region" else "Grad-CAM"),
        theme.chip("Names the finding type", strong="yes" if spec.reports_finding_type else "no"),
        theme.chip("Current version", strong=prof.version),
        *[theme.chip(v.version, strong=f"from {v.effective:%b %Y}") for v in spec.versions]))
    st.html(f'<div class="pl-sub" style="margin-top:8px">{theme.esc(spec.description)}</div>')

    sens, prec, fp = prof.overall
    theme.stats([
        ("Exams with a 12-month outcome", f"{prof.n_exams:,}", f"{prof.n_cancers} cancers"),
        ("Cancers marked", f"{sens.value:.0%}" if sens.n else "–", f"95% interval {sens.ci_low:.0%} to {sens.ci_high:.0%}"),
        ("Marks on a cancer", f"{prec.value:.1%}" if prec.n else "–", f"of {prec.n:,} marks"),
        ("False marks per exam", f"{fp.value:.2f}" if fp.n else "–", "reading burden"),
    ])

    left, right = st.columns(2)
    with left:
        theme.heading(f"Strengths ({len(prof.strengths)})")
        _statements(prof.strengths, model_id, "strength")
    with right:
        theme.heading(f"Weaknesses ({len(prof.weaknesses)})")
        _statements(prof.weaknesses, model_id, "weakness")
    if prof.found_by_type:
        _by_type(prof, spec.label)
    if prof.changes:
        theme.heading("Version changes")
        _statements(prof.changes, model_id, "change")

    theme.heading(f"Published evidence for this kind of model ({len(prof.priors)})")
    checked = [s for s in prof.priors if s.status in ("confirmed", "contradicted")]
    open_ = [s for s in prof.priors if s.status not in ("confirmed", "contradicted")]
    if not prof.priors:
        st.html(theme.card("No published priors loaded. See the Evidence page.", "note"))
    for group, title in [(checked, None), (open_, f"Not seen or not yet testable here ({len(open_)})")]:
        if not group:
            continue
        box = st.expander(title) if title else st.container()
        cols = box.columns(2)
        for i, s in enumerate(group):
            cols[i % 2].html(_prior(s, kb_by_id))

    theme.heading("Subgroup explorer")
    _explorer(p, model_id)

    theme.heading("Over time")
    ts = ev.time_series(model_id)
    if len(ts):
        st.plotly_chart(charts.trends(ts, model_id), config=theme.PLOT_CONFIG, key=f"trend_{model_id}")
        st.html('<div class="pl-muted">Marks per exam is known the day an exam is run. Accuracy needs the 12-month '
                'outcome, so the last year is blank: a version change shows up in burden long before it can show '
                'up in accuracy.</div>')
        with st.expander("Table view"):
            st.dataframe(ts.assign(quarter=ts.quarter.dt.strftime("%Y-%m")), hide_index=True)
        versions = ev.by_version(model_id)
        if len(versions) > 1:
            st.dataframe(pd.DataFrame({
                "Version": versions.version, "Live from": versions.effective, "Exams": versions.exams,
                "Marks per exam": versions.marks_per_exam.round(2), "Exams with outcome": versions.matured_exams,
                "Cancers marked": versions.sensitivity, "Marks on a cancer": versions.mark_precision}),
                hide_index=True, column_config={
                    "Cancers marked": st.column_config.NumberColumn(format="percent"),
                    "Marks on a cancer": st.column_config.NumberColumn(format="percent")})

    theme.heading("Model against model")
    _against(p)
    theme.footer()
