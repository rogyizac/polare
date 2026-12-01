"""Subgroup evaluation: the script that measures each model against 12-month outcomes.

Three metrics, each with n and a confidence interval:
- mark precision   of the regions a model marked, how many were on a cancer
- sensitivity      of the cancers, how many the model marked (by TRUE lesion type, known from
                   the report and pathology, so it also works for models that give no type)
- false marks/exam the reading burden a model adds

`scan()` compares every subgroup (each value of each registered parameter, plus score band
and agreement with the other model) against everything else, tests the difference, and
controls the false-discovery rate, so a "weakness" is not just a small-sample accident.

Only matured exams are used (see curation): no peeking at outcomes that are not in yet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from polare.agent.curation import Ledger
from polare.contracts import Evidence, EvidenceSource, SubgroupResult
from polare.data import parameters as P
from polare.data.models import get_model, label

TYPES = ["mass", "calcification", "asymmetry", "architectural_distortion"]
MIN_MARKS, MIN_CANCERS, MIN_EXAMS = 30, 20, 100   # smallest subgroup worth testing, per metric
FDR = 0.01              # false-discovery rate for calling a strength or weakness
RATIO, GAP = 1.5, 0.10  # smallest effect worth reporting: rate ratio (precision, false marks), sensitivity gap
MARK_ONLY = ["score_band", "agreement"]   # subgroups that exist per mark, not per exam


# ---------------------------------------------------------------- statistics

def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def shrink(k: float, n: int, parent: float, weight: float = 8.0) -> float:
    """Pull a small-sample rate toward its parent so one lucky case cannot make a context 'trusted'."""
    return (k + weight * parent) / (n + weight)


def _two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


def p_two_proportions(k1: float, n1: int, k2: float, n2: int) -> float:
    if min(n1, n2) == 0:
        return 1.0
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    return 1.0 if se == 0 else _two_sided((k1 / n1 - k2 / n2) / se)


def p_rate_ratio(c1: float, e1: int, c2: float, e2: int) -> float:
    """Two Poisson rates (events per exam), compared on the log scale."""
    if min(e1, e2) == 0 or c1 + c2 == 0:
        return 1.0
    a, b = c1 + 0.5, c2 + 0.5
    return _two_sided((math.log(a / e1) - math.log(b / e2)) / math.sqrt(1 / a + 1 / b))


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(n)
    running = 1.0
    for rank, i in zip(range(n, 0, -1), order[::-1]):
        running = min(running, pvals[i] * n / rank)
        q[i] = running
    return q.tolist()


# ---------------------------------------------------------------- evaluator

def _tested_values(param: str, observed) -> list[str]:
    """Which values of a parameter to test. Two-valued parameters are tested once."""
    vals = [v for v in observed if v not in (P.UNKNOWN, "single", "nan")]
    if param in P.FOCUS_VALUE:
        return [v for v in vals if v == P.FOCUS_VALUE[param]]
    if set(vals) <= {"yes", "no"}:
        return [v for v in vals if v == "yes"]
    order = P.VALUE_ORDER.get(param, sorted(vals))
    return sorted(vals, key=lambda v: order.index(v) if v in order else len(order))


@dataclass
class Evaluator:
    ledger: Ledger
    _scans: dict = field(default_factory=dict, repr=False)
    _memo: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        L = self.ledger
        self.marks = L.marks[L.marks.matured]
        self.model_exams = L.model_exams
        self.cancers = L.cancers
        self.baseline = float(self.marks.hit.mean()) if len(self.marks) else 0.0

    # ---------------- selections

    def _select(self, frame: pd.DataFrame, model_id: str, version: Optional[str], filters: dict) -> pd.DataFrame:
        df = frame[frame.model_id == model_id]
        if version:
            df = df[df.model_version == version]
        for col, val in filters.items():
            df = df[df[col].isin(val)] if isinstance(val, list) else df[df[col] == val]
        return df

    def past(self, kind: str, model_id: str, **filters) -> pd.DataFrame:
        """The matured rows behind a number: this model's marks ("marks") or the cancers on exams it
        ran on ("cancers"). A filter value may be a list, meaning any of them."""
        return self._select(self.marks if kind == "marks" else self.cancers, model_id, None, filters)

    def _context(self, model_id: str, version: Optional[str], filters: dict) -> str:
        scope = f"{label(model_id)} {version}" if version else label(model_id)
        return " · ".join([scope] + [str(v).replace("_", " ") for v in filters.values()])

    # ---------------- the three metrics

    def mark_counts(self, model_id: str, version: Optional[str] = None, **filters) -> tuple[int, int]:
        key = ("mc", model_id, version, tuple(sorted(filters.items())))
        if key not in self._memo:
            df = self._select(self.marks, model_id, version, filters)
            self._memo[key] = (int(df.hit.sum()), len(df))
        return self._memo[key]

    def mark_precision(self, model_id: str, version: Optional[str] = None, **filters) -> Evidence:
        k, n = self.mark_counts(model_id, version, **filters)
        lo, hi = wilson(k, n)
        return Evidence(metric="mark_precision", context=self._context(model_id, version, filters),
                        value=round(k / n, 4) if n else 0.0, ci_low=round(lo, 4), ci_high=round(hi, 4), n=n,
                        source=EvidenceSource.LOCAL if n else EvidenceSource.NONE)

    def sensitivity(self, model_id: str, version: Optional[str] = None, **filters) -> Evidence:
        """Filters apply to cancers: finding_type is the TRUE lesion type from the report and pathology."""
        df = self._select(self.cancers, model_id, version, filters)
        k, n = int(df.found.sum()), len(df)
        lo, hi = wilson(k, n)
        return Evidence(metric="sensitivity", context=self._context(model_id, version, filters),
                        value=round(k / n, 4) if n else 0.0, ci_low=round(lo, 4), ci_high=round(hi, 4), n=n,
                        source=EvidenceSource.LOCAL if n else EvidenceSource.NONE)

    def fp_per_exam(self, model_id: str, version: Optional[str] = None, finding_type: Optional[str] = None,
                    **filters) -> Evidence:
        false = self._select(self.marks[~self.marks.hit], model_id, version, filters)
        if finding_type:
            false = false[false.finding_type == finding_type]
        n = len(self._select(self.model_exams, model_id, version, filters))
        c = len(false)
        half = 1.96 * math.sqrt(max(c, 1)) / n if n else 0.0
        ctx = self._context(model_id, version, {"type": finding_type, **filters} if finding_type else filters)
        return Evidence(metric="fp_per_exam", context=ctx, value=round(c / n, 4) if n else 0.0,
                        ci_low=round(max(0.0, c / n - half), 4) if n else 0.0,
                        ci_high=round(c / n + half, 4) if n else 0.0, n=n,
                        source=EvidenceSource.LOCAL if n else EvidenceSource.NONE)

    # ---------------- subgroup scan

    def scan(self, model_id: str) -> list[SubgroupResult]:
        if model_id not in self._scans:
            self._scans[model_id] = self._scan(model_id)
        return self._scans[model_id]

    def _scan(self, model_id: str) -> list[SubgroupResult]:
        typed = get_model(model_id).reports_finding_type
        mark_types = [None] + (TYPES if typed else [])
        marks = self.marks[self.marks.model_id == model_id]
        exams = self.model_exams[self.model_exams.model_id == model_id]
        cancers = self.cancers[self.cancers.model_id == model_id]
        keys = self.ledger.keys
        rows: list[dict] = []

        def add(metric, ftype, param, value, k, n, rk, rn, min_n, pval, lo, hi):
            rows.append({"metric": metric, "finding_type": ftype, "parameter": param, "value": str(value),
                         "k": float(k), "n": int(n), "rate": k / n if n else 0.0, "ci_low": lo, "ci_high": hi,
                         "rest_rate": rk / rn if rn else 0.0, "rest_n": int(rn),
                         "p": pval, "enough": n >= min_n and rn >= min_n})

        def proportions(metric, ftype, df, col, params, min_n):
            for param in params:
                g = df.groupby(param)[col].agg(["sum", "size"])
                K, N = g["sum"].sum(), g["size"].sum()
                for v in _tested_values(param, g.index):
                    k, n = g.loc[v, "sum"], g.loc[v, "size"]
                    add(metric, ftype, param, v, k, n, K - k, N - n, min_n,
                        p_two_proportions(k, n, K - k, N - n), *wilson(k, n))

        for t in mark_types:
            proportions("mark_precision", t, marks if t is None else marks[marks.finding_type == t], "hit",
                        keys + MARK_ONLY, MIN_MARKS)
            false = marks[~marks.hit] if t is None else marks[~marks.hit & (marks.finding_type == t)]
            for param in keys:
                per_exam, counts = exams.groupby(param).size(), false.groupby(param).size()
                E, C = per_exam.sum(), counts.sum()
                for v in _tested_values(param, per_exam.index):
                    c, e = counts.get(v, 0), per_exam[v]
                    half = 1.96 * math.sqrt(max(c, 1)) / e
                    add("fp_per_exam", t, param, v, c, e, C - c, E - e, MIN_EXAMS,
                        p_rate_ratio(c, e, C - c, E - e), max(0.0, c / e - half), c / e + half)
        for t in [None] + TYPES:
            proportions("sensitivity", t, cancers if t is None else cancers[cancers.finding_type == t], "found",
                        keys + (["finding_type"] if t is None else []), MIN_CANCERS)

        return self._verdicts(model_id, rows)

    @staticmethod
    def _verdicts(model_id: str, rows: list[dict]) -> list[SubgroupResult]:
        # control false discoveries within each family of questions: one metric, one finding type
        for family in {(r["metric"], r["finding_type"]) for r in rows}:
            tested = [r for r in rows if (r["metric"], r["finding_type"]) == family and r["enough"]]
            for r, q in zip(tested, benjamini_hochberg([r["p"] for r in tested])):
                r["q"] = q
        out = []
        for r in rows:
            q, rate, rest = r.get("q"), r["rate"], r["rest_rate"]
            verdict = "insufficient" if q is None else "neutral"
            if q is not None and q < FDR:
                if r["metric"] == "sensitivity":
                    better, worse = rate - rest >= GAP, rest - rate >= GAP
                else:
                    up = rate >= RATIO * rest and rate > 0
                    down = rate * RATIO <= rest
                    better, worse = (down, up) if r["metric"] == "fp_per_exam" else (up, down)
                verdict = "strength" if better else "weakness" if worse else "neutral"
            out.append(SubgroupResult(
                model_id=model_id, metric=r["metric"], finding_type=r["finding_type"], parameter=r["parameter"],
                value=r["value"], k=r["k"], n=r["n"], rate=round(rate, 4), ci_low=round(r["ci_low"], 4),
                ci_high=round(r["ci_high"], 4), rest_rate=round(rest, 4), rest_n=r["rest_n"],
                q_value=None if q is None else round(q, 5), verdict=verdict))
        return out

    def result(self, model_id: str, metric: str, finding_type: Optional[str], parameter: str,
               value: str) -> Optional[SubgroupResult]:
        key = ("idx", model_id)
        if key not in self._memo:
            self._memo[key] = {(r.metric, r.finding_type, r.parameter, r.value): r for r in self.scan(model_id)}
        return self._memo[key].get((metric, finding_type, parameter, value))

    def scan_frame(self, model_id: str) -> pd.DataFrame:
        return pd.DataFrame([r.model_dump() for r in self.scan(model_id)])

    # ---------------- over time and across versions

    def time_series(self, model_id: str) -> pd.DataFrame:
        """Per quarter: marks per exam (known at once) and, where outcomes are in, precision,
        sensitivity and false marks per exam. `complete` says whether the whole quarter has matured."""
        L = self.ledger
        ai = L.world.ai_exams[L.world.ai_exams.model_id == model_id].merge(
            L.exams[["exam_id", "exam_date", "status"]], on="exam_id")
        if ai.empty:
            return pd.DataFrame()
        ai["quarter"] = ai.exam_date.dt.to_period("Q").dt.start_time
        marks = L.marks[L.marks.model_id == model_id].assign(
            quarter=lambda d: d.exam_date.dt.to_period("Q").dt.start_time)
        ca = self.cancers[self.cancers.model_id == model_id].assign(
            quarter=lambda d: d.exam_date.dt.to_period("Q").dt.start_time)
        g = ai.groupby("quarter")
        ts = pd.DataFrame({"exams": g.size(), "model_version": g.model_version.agg(lambda s: s.mode().iat[0]),
                           "complete": g.status.agg(lambda s: bool((s == "matured").all()))})
        ts["marks_per_exam"] = marks.groupby("quarter").size().reindex(ts.index, fill_value=0) / ts.exams
        m = marks[marks.matured].groupby("quarter").hit.agg(["sum", "size"]).reindex(ts.index)
        ts["mark_precision"] = (m["sum"] / m["size"]).where(ts.complete)
        ts["fp_per_exam"] = ((m["size"] - m["sum"]) / ts.exams).where(ts.complete)
        ts["sensitivity"] = ca.groupby("quarter").found.mean().reindex(ts.index).where(ts.complete)
        return ts.reset_index()

    def by_version(self, model_id: str) -> pd.DataFrame:
        L, rows = self.ledger, []
        ai = L.world.ai_exams[(L.world.ai_exams.model_id == model_id) & L.world.ai_exams.exam_id.isin(L.exams.exam_id)]
        marks = L.marks[L.marks.model_id == model_id]
        for v in get_model(model_id).versions:
            n = int((ai.model_version == v.version).sum())
            if n == 0:
                continue
            mv = marks[marks.model_version == v.version]
            row = {"version": v.version, "effective": v.effective, "exams": n, "marks_per_exam": len(mv) / n,
                   "matured_exams": int((self.model_exams.model_id.eq(model_id)
                                         & self.model_exams.model_version.eq(v.version)).sum())}
            for t in TYPES if get_model(model_id).reports_finding_type else []:
                row[f"{t}_marks_per_exam"] = float((mv.finding_type == t).sum()) / n
            for name, e in [("mark_precision", self.mark_precision(model_id, v.version)),
                            ("sensitivity", self.sensitivity(model_id, v.version)),
                            ("fp_per_exam", self.fp_per_exam(model_id, v.version))]:
                row[name], row[name + "_n"] = (e.value if e.n else None), e.n
            rows.append(row)
        return pd.DataFrame(rows)

    def marks_per_exam(self, model_id: str, version: str, finding_type: Optional[str] = None) -> tuple[int, int]:
        """(marks, exams) for one version using every exam so far: needs no outcome, so it is current."""
        L = self.ledger
        ai = L.world.ai_exams[(L.world.ai_exams.model_id == model_id) & (L.world.ai_exams.model_version == version)
                              & L.world.ai_exams.exam_id.isin(L.exams.exam_id)]
        mv = L.marks[(L.marks.model_id == model_id) & (L.marks.model_version == version)]
        if finding_type:
            mv = mv[mv.finding_type == finding_type]
        return len(mv), len(ai)

    # ---------------- model against model

    def head_to_head(self) -> pd.DataFrame:
        """Sensitivity by true lesion type on cancers where every model ran: who finds what."""
        models = [m.model_id for m in self.ledger.world.models]
        wide = self.cancers.pivot_table(index=["exam_id", "finding_type"], columns="model_id", values="found",
                                        aggfunc="first").dropna().reset_index()
        rows = []
        for t in TYPES + [None]:
            df = wide if t is None else wide[wide.finding_type == t]
            row = {"finding_type": t or "all", "n": len(df)}
            for m in models:
                row[m] = float(df[m].mean()) if len(df) and m in df else None
            row["any"] = float(df[models].any(axis=1).mean()) if len(df) else None
            rows.append(row)
        return pd.DataFrame(rows)

    def agreement_table(self) -> pd.DataFrame:
        g = self.marks[self.marks.agreement != "single"].groupby(["model_id", "agreement"]).hit.agg(["sum", "size"])
        g["precision"] = g["sum"] / g["size"]
        return g.reset_index().rename(columns={"sum": "cancers", "size": "marks"})
