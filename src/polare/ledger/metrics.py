"""Performance ledger: what each vendor's history says, in context.

Key rules
- Truth is the 12-month outcome, not the radiologist read. Radiologist agreement is
  tracked separately (it is agreement, not accuracy).
- No peeking: only exams with complete follow-up as of `as_of` count
  (exam_date <= as_of - followup_days). Set followup_days=0 for a demo of
  "what if outcomes were instant".
- Small subgroups are shrunk toward their parent rate so one lucky case
  doesn't create a "trusted" context.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from polare.contracts import Evidence
from polare.data.loaders import World

HIT_RADIUS = 0.10        # mark within this distance of the true lesion = hit
CONCORDANCE_RADIUS = 0.08
RAD_RADIUS = 0.12
SCORE_BANDS = [0, 40, 70, 101]
SCORE_LABELS = ["low (<40)", "mid (40-70)", "high (>=70)"]
SHRINK_K = 20            # pseudo-counts toward parent rate
CONTEXT_TEXT = {("dense", True): "breasts are dense (C/D)", ("has_prior", False): "no prior is available",
                ("implants", True): "implants are present", ("dense", False): "breasts are not dense",
                ("has_prior", True): "a prior is available"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def shrink(k: int, n: int, parent: float, kk: int = SHRINK_K) -> float:
    return (k + kk * parent) / (n + kk)


def annotate_marks(w: World) -> pd.DataFrame:
    """Add hit / concordance / score band columns to every AI mark."""
    m = w.marks.copy()
    m["score_band"] = pd.cut(m["score"], SCORE_BANDS, labels=SCORE_LABELS, right=False).astype(str)

    # hit = mark lands on the true cancer
    oc = w.outcomes.loc[w.outcomes.cancer_within_12mo,
                        ["exam_id", "laterality", "lesion_x", "lesion_y", "finding_type", "detection_mode"]]
    oc = oc.rename(columns={"laterality": "lesion_lat", "finding_type": "lesion_type"})
    m = m.merge(oc, on="exam_id", how="left")
    dist = np.hypot(m["x"] - m["lesion_x"], m["y"] - m["lesion_y"])
    m["hit"] = (m["laterality"] == m["lesion_lat"]) & (dist <= HIT_RADIUS)

    # vendor concordance: how many vendors marked the same spot (incl. self)
    key = ["exam_id", "laterality", "view"]
    pairs = m[key + ["mark_id", "vendor", "x", "y"]].merge(
        m[key + ["vendor", "x", "y"]], on=key, suffixes=("", "_o"))
    pairs = pairs[np.hypot(pairs.x - pairs.x_o, pairs.y - pairs.y_o) <= CONCORDANCE_RADIUS]
    conc = pairs.groupby(["exam_id", "vendor", "mark_id"])["vendor_o"].nunique().rename("vendor_concordance")
    m = m.merge(conc.reset_index(), on=["exam_id", "vendor", "mark_id"], how="left")
    m["vendor_concordance"] = m["vendor_concordance"].fillna(1).astype(int)

    # radiologist concordance: radiologist recorded a finding at the same spot
    rf = w.rad_findings.rename(columns={"laterality": "rlat", "x": "rx", "y": "ry", "finding_type": "rtype"})
    rp = m[["exam_id", "vendor", "mark_id", "laterality", "x", "y"]].merge(rf, on="exam_id")
    rp = rp[(rp.laterality == rp.rlat) & (np.hypot(rp.x - rp.rx.fillna(rp.x), rp.y - rp.ry.fillna(rp.y)) <= RAD_RADIUS)]
    rp = rp[["exam_id", "vendor", "mark_id"]].drop_duplicates().assign(rad_concordant=True)
    m = m.merge(rp, on=["exam_id", "vendor", "mark_id"], how="left")
    m["rad_concordant"] = m["rad_concordant"].fillna(False).astype(bool)
    return m


@dataclass
class Ledger:
    world: World
    as_of: pd.Timestamp
    followup_days: int = 365

    def __post_init__(self):
        self.as_of = pd.Timestamp(self.as_of)
        self._cache: dict = {}
        cutoff = self.as_of - pd.Timedelta(days=self.followup_days)
        self.all_marks = annotate_marks(self.world)
        self.marks = self.all_marks[self.all_marks.exam_date <= cutoff]
        ex = self.world.exams[self.world.exams.exam_date <= cutoff]
        self.cancers = ex.merge(self.world.outcomes[self.world.outcomes.cancer_within_12mo], on="exam_id")
        # which vendors hit each cancer
        hits = self.marks[self.marks.hit].groupby(["exam_id", "vendor"]).size().rename("n").reset_index()
        self.cancer_hits = hits
        self.global_precision = float(self.marks.hit.mean()) if len(self.marks) else 0.0

    # ---------------- mark-level: "when this vendor marks something like this, how often is it cancer?"

    def mark_precision(self, vendor: str, parent: Optional[float] = None, **filters) -> Evidence:
        key = ("mp", vendor, parent, tuple(sorted(filters.items())))
        if key not in self._cache:
            self._cache[key] = self._mark_precision(vendor, parent, **filters)
        return self._cache[key]

    def _mark_precision(self, vendor: str, parent: Optional[float] = None, **filters) -> Evidence:
        df = self.marks[self.marks.vendor == vendor]
        for col, val in filters.items():
            df = df[df[col] == val]
        k, n = int(df.hit.sum()), len(df)
        lo, hi = wilson(k, n)
        p = shrink(k, n, parent if parent is not None else self.vendor_precision(vendor))
        ctx = " | ".join([vendor] + [f"{c}={v}" for c, v in filters.items()])
        return Evidence(metric="mark_precision", context=ctx, value=round(p, 4),
                        ci_low=round(lo, 4), ci_high=round(hi, 4), n=n)

    def vendor_precision(self, vendor: str) -> float:
        key = ("vp", vendor)
        if key not in self._cache:
            df = self.marks[self.marks.vendor == vendor]
            self._cache[key] = shrink(int(df.hit.sum()), len(df), self.global_precision)
        return self._cache[key]

    # ---------------- exam-level: "how often does this vendor find cancers like this?"

    def sensitivity(self, vendor: str, **filters) -> Evidence:
        """filters on cancer exam columns, e.g. finding_type='calcification', dense=True, has_prior=False."""
        ca = self.cancers
        for col, val in filters.items():
            ca = ca[ca[col] == val]
        found = ca.exam_id.isin(self.cancer_hits.loc[self.cancer_hits.vendor == vendor, "exam_id"])
        k, n = int(found.sum()), len(ca)
        lo, hi = wilson(k, n)
        ctx = " | ".join([vendor] + [f"{c}={v}" for c, v in filters.items()])
        return Evidence(metric="sensitivity", context=ctx, value=round(k / n, 4) if n else 0.0,
                        ci_low=round(lo, 4), ci_high=round(hi, 4), n=n)

    def blind_spots(self, exam: dict, min_n: int = 15, gap: float = 0.15) -> list[dict]:
        """Lesion types where a vendor's sensitivity in this exam's context is well below its overall
        sensitivity for that type. Tells the radiologist: no mark here is NOT reassuring."""
        out = []
        ctx = {"dense": bool(exam["dense"]), "has_prior": bool(exam["has_prior"])}
        if exam.get("implants"):
            ctx["implants"] = True
        for v in self.world.vendors:
            for t in ["mass", "calcification", "asymmetry", "architectural_distortion"]:
                base = self.sensitivity(v, finding_type=t)
                for c, val in ctx.items():
                    e = self.sensitivity(v, finding_type=t, **{c: val})
                    if e.n >= min_n and base.value - e.value >= gap:
                        out.append({"vendor": v, "finding_type": t, "context": CONTEXT_TEXT.get((c, val), f"{c}={val}"),
                                    "sensitivity": e.value, "baseline": base.value, "n": e.n})
        return out

    # ---------------- over time

    def time_series(self, vendor: str, freq: str = "QE", use_all: bool = True) -> pd.DataFrame:
        """Quarterly mark precision, sensitivity and FP marks/exam. use_all=True ignores the follow-up
        cutoff (fine for the dashboard; label it 'outcomes still maturing' for recent quarters)."""
        marks = self.all_marks if use_all else self.marks
        mv = marks[marks.vendor == vendor].set_index("exam_date")
        ex = self.world.exams.set_index("exam_date")
        n_exams = ex.resample(freq).size().rename("exams")
        prec = mv.resample(freq)["hit"].mean().rename("mark_precision")
        fp = mv[~mv.hit].resample(freq).size().rename("fp_marks")
        allca = self.world.exams.merge(self.world.outcomes[self.world.outcomes.cancer_within_12mo], on="exam_id")
        hit_ids = set(marks.loc[marks.hit & (marks.vendor == vendor), "exam_id"])
        allca["found"] = allca.exam_id.isin(hit_ids)
        sens = allca.set_index("exam_date").resample(freq)["found"].mean().rename("sensitivity")
        ver = mv.resample(freq)["model_version"].agg(lambda s: s.mode().iat[0] if len(s) else None)
        ts = pd.concat([n_exams, prec, fp, sens, ver.rename("model_version")], axis=1)
        ts["fp_per_exam"] = ts["fp_marks"] / ts["exams"]
        return ts.reset_index().rename(columns={"index": "quarter", "exam_date": "quarter"})

    def scorecard(self) -> pd.DataFrame:
        rows = []
        for v in self.world.vendors:
            mv = self.marks[self.marks.vendor == v]
            n_ex = self.world.exams[self.world.exams.exam_date <= self.as_of - pd.Timedelta(days=self.followup_days)].shape[0]
            s = self.sensitivity(v)
            rows.append({"vendor": v, "sensitivity": s.value, "sens_ci": f"{s.ci_low:.2f}-{s.ci_high:.2f}",
                         "mark_precision": round(float(mv.hit.mean()), 3) if len(mv) else None,
                         "fp_marks_per_exam": round(float((~mv.hit).sum()) / max(n_ex, 1), 3),
                         "rad_agreement": round(float(mv.rad_concordant.mean()), 3) if len(mv) else None,
                         "n_marks": len(mv), "n_cancers": s.n})
        return pd.DataFrame(rows)
