"""Read an exam that is not in the ledger against the ledger's history.

The reading-time assist (agent/assist.py) answers "how have marks like this held up here?" for an
exam on the worklist. Sometimes the exam is not part of the record at all: a real image shown for
a demonstration, with marks that are simulated or that come from a model run on the spot. This
module builds the same `ExamBrief` for such an exam without adding it to anything.

How: the evaluator is wrapped so that lookups about "this exam" (its marks, which models ran, its
context) see the outside exam, while every count still comes from the untouched history. The
outside exam's marks never enter `Evaluator.marks`, a profile, a scan or a similar-case pile.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from polare.agent.assist import brief_for_exam
from polare.agent.curation import AGREE_MARGIN, SCORE_BANDS, SCORE_LABELS
from polare.contracts import AIOutput, ExamBrief, ExamContext, WhyRow
from polare.data import parameters as P
from polare.data.loaders import MARK_COLUMNS
from polare.pipeline import Pipeline


class _With:
    """A read-only view of an object with a few attributes replaced. Everything else passes through."""

    def __init__(self, base, **replaced):
        self.__dict__.update(_base=base, _replaced=replaced)

    def __getattr__(self, name):
        replaced = self.__dict__["_replaced"]
        return replaced[name] if name in replaced else getattr(self.__dict__["_base"], name)

    def __setattr__(self, name, value):
        raise AttributeError("An overlay is read-only: the history behind it must not change.")


def annotate(outputs: list[AIOutput], attributes: dict[str, str], keys: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(marks, inference log) for the outside exam, labeled the way the ledger labels its own marks:
    a score band, and whether another model flagged the same area on the same view."""
    ai = pd.DataFrame([o.model_dump(mode="json", exclude={"marks"}) for o in outputs])
    marks = pd.DataFrame([{"exam_id": o.exam_id, "model_id": o.model_id, "model_version": o.model_version,
                           **m.model_dump(mode="json")} for o in outputs for m in o.marks], columns=MARK_COLUMNS)
    marks["score_band"] = pd.cut(marks["score"], SCORE_BANDS, labels=SCORE_LABELS, right=False).astype(str)
    together = len(outputs) > 1
    agreement = []
    for m in marks.itertuples():
        others = marks[(marks.model_id != m.model_id) & (marks.laterality == m.laterality) & (marks.view == m.view)]
        near = np.hypot(others.x - m.x, others.y - m.y) <= np.maximum(others.radius, m.radius) + AGREE_MARGIN
        agreement.append("both" if bool(near.any()) else "only" if together else "single")
    marks["agreement"] = agreement
    for key in keys:   # the exam's own context on every mark, exactly like a ledger row
        marks[key] = attributes.get(key, P.UNKNOWN)
    return marks, ai


def brief(pipeline: Pipeline, outputs: list[AIOutput], context: ExamContext,
          rows: tuple[WhyRow, ...] = ()) -> tuple[ExamBrief, pd.DataFrame]:
    """The exam brief for an outside exam, and its marks. `rows` are appended to every card's "Why",
    for example to say that the marks are simulated and where the history comes from."""
    ev, L = pipeline.evaluator, pipeline.ledger
    attributes = {key: context.attributes.get(key, P.UNKNOWN) for key in L.keys}
    full = ExamContext(exam_id=context.exam_id, attributes=attributes, provenance=context.provenance)
    marks, ai = annotate(outputs, attributes, L.keys)
    ledger = _With(L, marks=marks, world=_With(L.world, ai_exams=ai), context=lambda exam_id: full)
    out = brief_for_exam(_With(ev, ledger=ledger), context.exam_id, pipeline.profiles)
    extra = list(rows)
    return out.model_copy(update={
        "cards": [c.model_copy(update={"why": list(c.why) + extra}) for c in out.cards],
        "blind_spots": [b.model_copy(update={"why": list(b.why) + extra[1:]}) for b in out.blind_spots],
    }), marks
