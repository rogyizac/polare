"""Past cases behind a line: the examples where a model failed and where it did not.

When Polare says "Many false hot spots with implants", the radiologist can open the past
exams that statement rests on, in two piles. What counts as failing depends on what the
line measures:

  marks     how often its marks are right     failed = the mark was not on a cancer
                                              held   = the mark was on a cancer
  cancers   how many cancers it marks         failed = the cancer got no mark
                                              held   = the cancer was marked

Every `line` carries a `group`: the ledger filters that define its past cases (a trust card's
"marks like this", a profile statement's subgroup). The counts here are the same counts the
line was built from, also split by breast density, and the whole view can be narrowed to one
density. Only exams with a known 12-month outcome are used, so nothing is peeked at.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from polare.agent import wording as W
from polare.agent.evaluation import Evaluator
from polare.agent.profile import PLURAL, marks_noun, type_label
from polare.contracts import AIMark, CaseExample, DensityCount, SimilarCases
from polare.data import geometry as geo
from polare.data import parameters as P
from polare.data.models import get_model

MARKS, CANCERS = "marks", "cancers"
SIDE = {"L": "left", "R": "right"}


def kind_of(metric: str) -> str:
    """Which past cases a measure rests on: sensitivity counts cancers, everything else counts marks."""
    return CANCERS if metric == "sensitivity" else MARKS


def _had_cancer(exam: pd.Series) -> bool:
    return pd.notna(exam["cancer"]) and bool(exam["cancer"])


def _cancer_xy(exam: pd.Series, laterality: str, view: str) -> tuple[Optional[float], Optional[float]]:
    """Roughly where the pathology report puts the cancer on this view; nothing if this breast had none."""
    if not _had_cancer(exam) or exam["ca_laterality"] != laterality or not isinstance(exam["ca_quadrant"], str):
        return None, None
    depth = None if pd.isna(exam["ca_depth"]) else float(exam["ca_depth"])
    x, y = geo.reported_xy(view, exam["ca_quadrant"], depth)
    return round(x, 4), round(y, 4)


def _outcome(exam: pd.Series, away: bool = False) -> str:
    if not _had_cancer(exam):
        return "No cancer within 12 months"
    kind = (PLURAL["calcification"] if exam["ca_type"] == "calcification" else type_label(exam["ca_type"])
            if isinstance(exam["ca_type"], str) else "cancer")
    side = SIDE.get(exam["ca_laterality"], "")
    return (f"Cancer within 12 months{', away from this mark' if away else ''}: {kind}"
            + (f", {side} breast" if side else ""))


def _as_mark(row) -> AIMark:
    return AIMark(mark_id=row.mark_id, laterality=row.laterality, view=row.view, x=row.x, y=row.y,
                  radius=row.radius, score=row.score, finding_type=row.finding_type)


def _mark_example(ev: Evaluator, row, exam: pd.Series) -> CaseExample:
    """One past mark: the view it sits on, and what the next 12 months showed."""
    what = "Hot spot" if row.finding_type == "unknown" else f"{type_label(row.finding_type).capitalize()} mark"
    x, y = _cancer_xy(exam, row.laterality, row.view)
    return CaseExample(
        exam_id=row.exam_id, exam_date=row.exam_date.date(), age=int(exam["age"]), density=str(exam["density"]),
        laterality=row.laterality, view=row.view, marks=[_as_mark(row)], hits=[row.mark_id] if row.hit else [],
        cancer_x=x, cancer_y=y, cancer_type=exam["ca_type"] if x is not None and isinstance(exam["ca_type"], str) else None,
        failed=not row.hit, caption=f"{what}, score {row.score:.0f}",
        outcome=_outcome(exam, away=not row.hit))


def _cancer_example(ev: Evaluator, row, exam: pd.Series) -> CaseExample:
    """One past cancer: the affected breast with this model's marks, on the view where it was marked
    (CC when it was missed)."""
    side = exam["ca_laterality"] if exam["ca_laterality"] in SIDE else "L"
    marks = ev.marks[(ev.marks.exam_id == row.exam_id) & (ev.marks.model_id == row.model_id)
                     & (ev.marks.laterality == side)]
    hits = marks[marks.hit]
    view = hits.view.iloc[0] if len(hits) else "CC"
    shown = marks[marks.view == view]
    x, y = _cancer_xy(exam, side, view)
    kind = (PLURAL["calcification"] if row.finding_type == "calcification" else type_label(row.finding_type)
            if isinstance(row.finding_type, str) else "cancer").capitalize()
    where = f", {exam['ca_quadrant']}" if isinstance(exam["ca_quadrant"], str) else ""
    mode = ", interval cancer" if row.detection_mode == "interval" else ""
    name = get_model(row.model_id).label
    return CaseExample(
        exam_id=row.exam_id, exam_date=row.exam_date.date(), age=int(exam["age"]), density=str(exam["density"]),
        laterality=side, view=view, marks=[_as_mark(m) for m in shown.itertuples()],
        hits=list(shown.loc[shown.hit, "mark_id"]), cancer_x=x, cancer_y=y, failed=not row.found,
        cancer_type=row.finding_type if x is not None and isinstance(row.finding_type, str) else None,
        caption=f"{kind}{where}{mode}",
        outcome=f"{name} marked it" if row.found else f"No mark from {name} on it")


def _by_density(frame: pd.DataFrame, col: str) -> list[DensityCount]:
    order = P.VALUE_ORDER["density"]
    present = [d for d in order if (frame.density == d).any()] + sorted(set(frame.density) - set(order))
    out = []
    for d in present:
        at = frame[frame.density == d]
        k, n = int(at[col].sum()), len(at)
        out.append(DensityCount(density=d, k=k, n=n, plain=W.one_in(k, n)))
    return out


def _recent(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Most recent first. One row per exam when there are enough exams to fill the pile, so the
    examples are not several marks from one exam; every row when there are only a few."""
    ordered = frame.sort_values(["exam_date", "exam_id"], ascending=[False, True])
    one_each = ordered.drop_duplicates("exam_id")
    return (one_each if len(one_each) >= limit else ordered).head(limit)


def similar_cases(ev: Evaluator, model_id: str, kind: str, group: dict, density: Optional[str] = None,
                  limit: int = 6) -> SimilarCases:
    """The past cases behind a line. `group` comes from that line (TrustCard, BlindSpot or
    ProfileStatement); `density` narrows the counts and the examples to one breast density."""
    spec, col = get_model(model_id), "hit" if kind == MARKS else "found"
    frame = ev.past(kind, model_id, **group)
    by_density = _by_density(frame, col)
    if density:
        frame = frame[frame.density == density]
    k, n = int(frame[col].sum()), len(frame)

    exams = ev.ledger.exams.set_index("exam_id")
    make = _mark_example if kind == MARKS else _cancer_example
    piles = {failed: [make(ev, row, exams.loc[row.exam_id])
                      for row in _recent(frame[frame[col] != failed], limit).itertuples()]
             for failed in (True, False)}

    named = group.get("finding_type") if isinstance(group.get("finding_type"), str) else None
    if kind == MARKS:
        summary = W.tally(k, n, f"{marks_noun(spec, named)} were on a cancer")
        failed_label, held_label = "Not on a cancer", "On a cancer"
    else:
        summary = f"{spec.label} marked " + W.tally(k, n, PLURAL.get(named, "cancers"))
        failed_label, held_label = "Missed", "Marked"
    return SimilarCases(model_id=model_id, kind=kind, density=density, k=k, n=n, plain=W.one_in(k, n),
                        summary=summary, by_density=by_density, failed_label=failed_label, held_label=held_label,
                        n_failed=n - k, n_held=k, failed=piles[True], held=piles[False])
