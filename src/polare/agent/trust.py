"""Deterministic trust scoring. The LLM explains; these rules decide.

Why: trust levels must be reproducible and auditable, and the demo must work
with no network. The agent (agent.py) adds narrative and can pull extra
evidence, but it never changes a trust level.

Score logic for one AI mark
  p_base  = historical precision of this vendor's marks in the same score band
            with the same number of agreeing vendors
  ratio   = precision in this exam's context (density, labeled type) / vendor's overall precision
  p       = p_base * clip(ratio, 1/3, 3)
  trust_score = p / (p + baseline), baseline = precision of all AI marks
              -> 0.5 means "as reliable as the average AI mark"
"""

from __future__ import annotations

import pandas as pd

from polare.contracts import BlindSpot, Evidence, ExamBrief, TrustCard, TrustLevel
from polare.ledger.metrics import Ledger

HIGH_T, LOW_T = 0.75, 0.35  # trust_score cut points (~3x and ~0.5x baseline)


def _level(score: float) -> TrustLevel:
    if score >= HIGH_T:
        return TrustLevel.HIGH
    if score < LOW_T:
        return TrustLevel.LOW
    return TrustLevel.MODERATE


def _pct(p: float) -> str:
    return "<1%" if 0 < p < 0.01 else f"{p:.0%}"


def score_mark(ledger: Ledger, mark: dict) -> TrustCard:
    v = mark["vendor"]
    conc = int(min(mark["vendor_concordance"], 3))
    vend_p = ledger.vendor_precision(v)

    base = ledger.mark_precision(v, score_band=mark["score_band"], vendor_concordance=conc)
    ctx_filters = {"dense": bool(mark["dense"])}
    if mark["finding_type"] != "unknown":
        ctx_filters["finding_type"] = mark["finding_type"]
    ctx = ledger.mark_precision(v, **ctx_filters)
    ratio = min(3.0, max(1 / 3, ctx.value / vend_p)) if vend_p > 0 else 1.0

    p = min(1.0, base.value * ratio)
    g = max(ledger.global_precision, 1e-6)
    ts = round(p / (p + g), 3)

    parts = [f"Historically, {v} marks with a {mark['score_band']} score"
             f"{' that ' + str(conc) + ' vendors agreed on' if conc > 1 else ' that no other vendor marked'}"
             f" were cancer {_pct(base.value)} of the time (n={base.n})."]
    if ratio < 0.7:
        parts.append(f"In this context ({ctx.context.split(' | ', 1)[-1]}) its marks are less reliable than usual "
                     f"({ctx.value:.1%} vs {vend_p:.1%}).")
    elif ratio > 1.4:
        parts.append(f"In this context ({ctx.context.split(' | ', 1)[-1]}) its marks are more reliable than usual "
                     f"({ctx.value:.1%} vs {vend_p:.1%}).")
    if base.n < 30:
        parts.append("Small sample: treat with caution.")

    return TrustCard(
        exam_id=mark["exam_id"], vendor=v, mark_id=mark["mark_id"],
        trust_level=_level(ts), trust_score=ts, vendor_concordance=int(mark["vendor_concordance"]),
        radiologist_concordance=None,  # unknown at read time; filled only in retrospective review
        evidence=[base, ctx, Evidence(metric="baseline_precision_all_vendors", context="all marks",
                                      value=round(g, 4), ci_low=round(g, 4), ci_high=round(g, 4),
                                      n=len(ledger.marks))],
        rationale=" ".join(parts), generated_by="rules",
    )


def brief_for_exam(ledger: Ledger, exam_id: str) -> ExamBrief:
    marks = ledger.all_marks[ledger.all_marks.exam_id == exam_id]
    exam = ledger.world.exams[ledger.world.exams.exam_id == exam_id].iloc[0].to_dict()
    cards = [score_mark(ledger, m) for m in marks.to_dict("records")]
    cards.sort(key=lambda c: -c.trust_score)
    spots = [BlindSpot(**b) for b in ledger.blind_spots(exam)]

    n_hi = sum(c.trust_level == TrustLevel.HIGH for c in cards)
    n_lo = sum(c.trust_level == TrustLevel.LOW for c in cards)
    if not cards:
        summary = "No AI marks on this exam."
    else:
        summary = f"{len(cards)} AI marks: {n_hi} high-trust, {n_lo} low-trust, {len(cards) - n_hi - n_lo} moderate."
    if spots:
        summary += " Blind-spot warning: " + "; ".join(
            f"{b.vendor} finds {b.finding_type.value.replace('_', ' ')} less often when {b.context} ({b.sensitivity:.0%} vs {b.baseline:.0%})"
            for b in spots) + "."
    return ExamBrief(exam_id=exam_id, as_of=pd.Timestamp(ledger.as_of).date(), summary=summary,
                     cards=cards, blind_spots=spots, generated_by="rules")
