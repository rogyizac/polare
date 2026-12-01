"""Polare demo UI.  Run: make app"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

from polare.agent import llm
from polare.agent.agent import assist
from polare.data.loaders import DEFAULT_DIR, load_world
from polare.ledger.metrics import Ledger

st.set_page_config(page_title="Polare", layout="wide")

# Hardcoded colors (white background)
VENDOR_COLORS = {"vendor_a": "#1f6fb2", "vendor_b": "#d9822b", "vendor_c": "#3a9a5b"}
TRUST_COLORS = {"high": "#1a7f37", "moderate": "#9a6700", "low": "#8c959f"}
PANELS = [("R", "CC"), ("L", "CC"), ("R", "MLO"), ("L", "MLO")]


@st.cache_resource
def get_world():
    if not (DEFAULT_DIR / "exams.jsonl").exists():
        st.error("No data yet. Run `make data` first.")
        st.stop()
    return load_world(DEFAULT_DIR)


@st.cache_resource
def get_ledger(as_of: str, followup: int):
    return Ledger(get_world(), as_of, followup)


@st.cache_data
def worklist_stats(as_of: str, followup: int) -> dict:
    from polare.agent.trust import score_mark
    led = get_ledger(as_of, followup)
    m = led.all_marks[(led.all_marks.exam_date >= as_of)
                      & (led.all_marks.exam_date < pd.Timestamp(as_of) + pd.Timedelta(days=31))]
    lv = [score_mark(led, r).trust_level.value for r in m.to_dict("records")]
    m = m.assign(lv=lv)
    return {"n": len(m), "low_pct": float((m.lv == "low").mean()), "high_pct": float((m.lv == "high").mean()),
            "hits": int(m.hit.sum()), "low_hits": int((m.hit & (m.lv == "low")).sum())}


def mirror(lat: str, x):
    """Display convention: right breast faces left, left breast faces right."""
    return 1 - x if lat == "R" else x


# ---------------------------------------------------------------- sidebar
w = get_world()
st.sidebar.title("Polare")
st.sidebar.markdown("*Your guiding star for breast imaging AI*")
st.sidebar.caption("Synthetic data · anonymized vendors · decision support only")
as_of = st.sidebar.date_input("Today (as-of date)", pd.Timestamp("2026-06-01")).isoformat()
followup = st.sidebar.select_slider("Follow-up required before an exam counts (days)", [0, 180, 365], value=365)
has_key = llm.is_configured()
use_llm = st.sidebar.toggle(f"LLM explanations ({llm.provider_name()})", value=has_key, disabled=not has_key,
                            help="Set LLM_PROVIDER plus its API key and model in .env. Rules-only mode works offline.")
reveal = st.sidebar.toggle("Reveal outcome (demo only)", value=False)
L = get_ledger(as_of, followup)

tab_read, tab_track, tab_truth = st.tabs(["Reading room", "Vendor track record", "Simulated ground truth"])

# ---------------------------------------------------------------- reading room
with tab_read:
    wl = w.exams[(w.exams.exam_date >= as_of) & (w.exams.exam_date < pd.Timestamp(as_of) + pd.Timedelta(days=31))]
    n_marks = L.all_marks.groupby("exam_id").size()
    wl = wl.assign(ai_marks=wl.exam_id.map(n_marks).fillna(0).astype(int))
    wl = wl[wl.ai_marks > 0]
    if wl.empty:
        st.info("No exams with AI marks in the 31 days after the as-of date.")
        st.stop()

    # worklist-level impact: how much of the AI noise can be de-emphasized?
    stats = worklist_stats(as_of, followup)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Exams with AI marks (next 31 days)", len(wl))
    m2.metric("AI marks to review", stats["n"])
    m3.metric("Low-trust marks", f"{stats['low_pct']:.0%}")
    m4.metric("Cancers among low-trust marks" if reveal else "High-trust marks",
              f"{stats['low_hits']} / {stats['hits']}" if reveal else f"{stats['high_pct']:.0%}")

    wl = wl.sort_values(["ai_marks", "exam_id"], ascending=[False, True])
    c1, c2 = st.columns([1, 3])
    with c1:
        st.subheader("Worklist")
        exam_id = st.radio("Exam", wl.exam_id.tolist()[:40], label_visibility="collapsed",
                           format_func=lambda e: f"{e} · {int(wl.set_index('exam_id').loc[e, 'ai_marks'])} marks")
        st.caption("Top 40 by number of AI marks")
    ex = wl.set_index("exam_id").loc[exam_id]

    with c2:
        st.subheader(f"Exam {exam_id}")
        st.caption(f"{ex.exam_date.date()} · age {ex.age} · density {ex.density} · "
                   f"{'prior available' if ex.has_prior else 'NO prior'}{' · implants' if ex.implants else ''}")

        with st.spinner("Reviewing AI marks..."):
            brief = assist(L, exam_id, use_llm=use_llm)
        st.info(brief.summary)
        for b in brief.blind_spots:
            st.warning(f"**Blind spot:** {b.vendor} finds {b.finding_type.value.replace('_', ' ')} less often when "
                       f"{b.context} ({b.sensitivity:.0%} vs {b.baseline:.0%} overall, n={b.n}). "
                       "No mark from this vendor is not reassuring.")

        # mark map
        marks = L.all_marks[L.all_marks.exam_id == exam_id].copy()
        trust = {(c.vendor, c.mark_id): c for c in brief.cards}
        marks["trust"] = [trust[(r.vendor, r.mark_id)].trust_level.value for r in marks.itertuples()]
        shown = set()
        fig = make_subplots(rows=1, cols=4, subplot_titles=[f"{lat} {v}" for lat, v in PANELS])
        for i, (lat, view) in enumerate(PANELS, start=1):
            path = "M 1.0 0 Q 0.0 0.5 1.0 1" if lat == "R" else "M 0.05 0 Q 1.05 0.5 0.05 1"
            fig.add_shape(type="path", path=path, line=dict(color="#c9ced6"), row=1, col=i)
            sub = marks[(marks.laterality == lat) & (marks.view == view)]
            for v, g in sub.groupby("vendor"):
                fig.add_trace(go.Scatter(
                    x=mirror(lat, g.x), y=g.y, mode="markers+text", text=g.mark_id.str.split("-").str[-1],
                    textposition="top center", name=v, legendgroup=v, showlegend=v not in shown,
                    marker=dict(size=10 + g.score / 6, color=VENDOR_COLORS.get(v, "#555"),
                                opacity=[1.0 if t == "high" else 0.7 if t == "moderate" else 0.25 for t in g.trust],
                                line=dict(width=[3 if t == "high" else 0 for t in g.trust], color="#1a7f37")),
                    hovertext=[f"{r.vendor} {r.mark_id}<br>score {r.score}<br>trust {r.trust}" for r in g.itertuples()],
                    hoverinfo="text"), row=1, col=i)
                shown.add(v)
            if reveal:
                oc = w.outcomes.set_index("exam_id").loc[exam_id]
                if oc.cancer_within_12mo and oc.laterality == lat:
                    fig.add_trace(go.Scatter(x=[mirror(lat, oc.lesion_x)], y=[oc.lesion_y], mode="markers", name="true cancer",
                                             showlegend=(view == "CC"),
                                             marker=dict(symbol="x", size=16, color="#cf222e")), row=1, col=i)
        fig.update_xaxes(range=[-0.05, 1.05], showticklabels=False, showgrid=False, zeroline=False)
        fig.update_yaxes(range=[1.05, -0.05], showticklabels=False, showgrid=False, zeroline=False)
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="#ffffff",
                          paper_bgcolor="#ffffff", legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig, width="stretch")

        st.markdown("#### Trust cards")
        for c in brief.cards:
            col = TRUST_COLORS[c.trust_level.value]
            st.markdown(
                f"<div style='border-left:6px solid {col};padding:6px 12px;margin:6px 0;background:#ffffff'>"
                f"<b>{c.vendor} · mark {c.mark_id.split('-')[-1]}</b> &nbsp; "
                f"<span style='color:{col};font-weight:600'>{c.trust_level.value.upper()}</span> "
                f"<span style='color:#57606a'>({c.trust_score:.2f}, {c.vendor_concordance} vendor(s) agree)</span>"
                f"<br>{c.rationale}</div>", unsafe_allow_html=True)
        if reveal:
            oc = w.outcomes.set_index("exam_id").loc[exam_id]
            rd = w.reads.set_index("exam_id").loc[exam_id]
            st.caption(f"Outcome: {'CANCER (' + str(oc.finding_type) + ', ' + str(oc.detection_mode) + ')' if oc.cancer_within_12mo else 'no cancer within 12 months'}"
                       f" · radiologist BI-RADS {rd.assessment}")
        st.caption(f"Generated by: {brief.generated_by}")

# ---------------------------------------------------------------- track record
with tab_track:
    st.subheader("Scorecard (exams with complete follow-up)")
    st.dataframe(L.scorecard(), hide_index=True, width="stretch")

    metric = st.selectbox("Trend", ["fp_per_exam", "sensitivity", "mark_precision"],
                          format_func={"fp_per_exam": "False-positive marks per exam",
                                       "sensitivity": "Sensitivity (cancers marked)",
                                       "mark_precision": "Mark precision"}.get)
    fig = go.Figure()
    for v in w.vendors:
        ts = L.time_series(v)
        fig.add_trace(go.Scatter(x=ts.quarter, y=ts[metric], name=v, mode="lines+markers",
                                 line=dict(color=VENDOR_COLORS.get(v, "#555"))))
        changes = ts[ts.model_version != ts.model_version.shift()].iloc[1:]
        for r in changes.itertuples():
            fig.add_vline(x=r.quarter, line=dict(color=VENDOR_COLORS.get(v, "#555"), dash="dot"))
            fig.add_annotation(x=r.quarter, y=1, yref="paper", text=r.model_version, showarrow=False,
                               font=dict(color=VENDOR_COLORS.get(v, "#555")))
    cutoff = pd.Timestamp(as_of) - pd.Timedelta(days=followup)
    fig.add_vrect(x0=cutoff, x1=pd.Timestamp(as_of), fillcolor="#eaeef2", opacity=0.6, line_width=0,
                  annotation_text="outcomes maturing", annotation_position="top left")
    fig.update_layout(height=380, plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
                      margin=dict(l=10, r=10, t=30, b=10))
    fig.update_xaxes(gridcolor="#eaeef2")
    fig.update_yaxes(gridcolor="#eaeef2")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Sensitivity by lesion type and context")
    rows = []
    for v in w.vendors:
        for t in ["mass", "calcification", "asymmetry", "architectural_distortion"]:
            for label, f in [("all", {}), ("dense (C/D)", {"dense": True}), ("no prior", {"has_prior": False}),
                             ("implants", {"implants": True})]:
                e = L.sensitivity(v, finding_type=t, **f)
                rows.append({"vendor": v, "lesion": t, "context": label,
                             "sens": f"{e.value:.0%} (n={e.n})"})
    st.dataframe(pd.DataFrame(rows).pivot_table(index=["vendor", "lesion"], columns="context", values="sens",
                                                aggfunc="first")[["all", "dense (C/D)", "no prior", "implants"]],
                 width="stretch")

# ---------------------------------------------------------------- ground truth
with tab_truth:
    st.caption("What the simulator built in. The ledger and agent should rediscover these from data alone.")
    import json
    stories = json.loads((DEFAULT_DIR / "vendor_stories.json").read_text())
    for v, s in stories.items():
        st.markdown(f"**{v}** — {s}")
