"""Synthetic screening-mammography world with three anonymized AI vendors.

Each vendor has deliberate, discoverable strengths and blind spots, plus model
updates that change performance over time. The ledger and agent should be able
to *rediscover* these from data alone — that is the demo.

Everything here is synthetic. No PHI, no real vendor performance.

Simplifications (say them out loud if a judge asks):
- Cancer prevalence is enriched (~2% of screens vs ~0.5% in practice) so subgroup
  metrics have usable sample sizes.
- A lesion has the same normalized (x, y) on CC and MLO.
- Cancers missed by the radiologist are all treated as interval cancers.

Run: python -m polare.data.simulator --out data/ --patients 8000 --seed 7
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from polare.contracts import (
    AIMark,
    AIOutput,
    Density,
    DetectionMode,
    Exam,
    Laterality,
    Outcome,
    RadiologistFinding,
    RadiologistRead,
    ScreeningAssessment,
    View,
)
from polare.contracts import (
    FindingType as FT,
)

START, END = date(2023, 1, 1), date(2026, 6, 30)
CANCER_RATE = 0.02  # enriched
LESION_TYPE_P = {FT.MASS: 0.45, FT.CALCIFICATION: 0.30, FT.ASYMMETRY: 0.10, FT.ARCHITECTURAL_DISTORTION: 0.15}
DENSITY_P = {Density.A: 0.10, Density.B: 0.40, Density.C: 0.40, Density.D: 0.10}
REAL_TYPES = list(LESION_TYPE_P)


# ---------------------------------------------------------------- vendors

@dataclass
class VendorProfile:
    vendor: str
    story: str                                   # the "ground truth" the agent should rediscover
    versions: list[tuple[date, str]]             # (effective date, version), ascending
    sens: dict[FT, float]                        # P(mark lesion) by lesion type, fatty breast, with prior
    dense_mult: dict[FT, float]                  # multiplier when density C/D
    no_prior_mult: float = 1.0
    implant_mult: float = 1.0
    fp_rate: float = 0.3                         # mean false-positive marks per exam (Poisson)
    fp_types: dict[FT, float] = field(default_factory=lambda: {t: 0.25 for t in REAL_TYPES})
    labels: set[FT] = field(default_factory=set)  # finding types this vendor labels; others -> unknown
    mislabel_p: float = 0.0
    operating_point: float = 50.0
    version_overrides: dict[str, dict] = field(default_factory=dict)

    def version_on(self, d: date) -> str:
        v = self.versions[0][1]
        for eff, ver in self.versions:
            if d >= eff:
                v = ver
        return v

    def params_on(self, d: date) -> dict:
        p = {"sens": dict(self.sens), "fp_rate": self.fp_rate}
        ov = self.version_overrides.get(self.version_on(d), {})
        for t, m in ov.get("sens_mult", {}).items():
            p["sens"][t] *= m
        if "fp_rate" in ov:
            p["fp_rate"] = ov["fp_rate"]
        return p


VENDORS: list[VendorProfile] = [
    VendorProfile(
        vendor="vendor_a",
        story="Strong overall and low noise, but misses calcifications in dense breasts. Labels calcifications only.",
        versions=[(START, "a-1.4")],
        sens={FT.MASS: 0.90, FT.CALCIFICATION: 0.90, FT.ASYMMETRY: 0.72, FT.ARCHITECTURAL_DISTORTION: 0.80},
        dense_mult={FT.MASS: 0.92, FT.CALCIFICATION: 0.50, FT.ASYMMETRY: 0.90, FT.ARCHITECTURAL_DISTORTION: 0.90},
        no_prior_mult=0.95, implant_mult=0.90,
        fp_rate=0.30, fp_types={FT.MASS: 0.4, FT.CALCIFICATION: 0.3, FT.ASYMMETRY: 0.2, FT.ARCHITECTURAL_DISTORTION: 0.1},
        labels={FT.CALCIFICATION},
    ),
    VendorProfile(
        vendor="vendor_b",
        story="Most sensitive but noisy, especially false-positive asymmetry marks. Update b-2.1 (Jul 2024) halved the noise.",
        versions=[(START, "b-2.0"), (date(2024, 7, 1), "b-2.1")],
        sens={FT.MASS: 0.93, FT.CALCIFICATION: 0.86, FT.ASYMMETRY: 0.86, FT.ARCHITECTURAL_DISTORTION: 0.84},
        dense_mult={t: 0.88 for t in REAL_TYPES},
        fp_rate=0.75, fp_types={FT.ASYMMETRY: 0.55, FT.MASS: 0.25, FT.CALCIFICATION: 0.10, FT.ARCHITECTURAL_DISTORTION: 0.10},
        labels=set(REAL_TYPES), mislabel_p=0.15,
        version_overrides={"b-2.1": {"fp_rate": 0.35}},
    ),
    VendorProfile(
        vendor="vendor_c",
        story="Best on calcifications; weak without priors and with implants. Update c-3.1 (Oct 2024) degraded mass detection. No type labels.",
        versions=[(START, "c-3.0"), (date(2024, 10, 1), "c-3.1")],
        sens={FT.MASS: 0.89, FT.CALCIFICATION: 0.96, FT.ASYMMETRY: 0.72, FT.ARCHITECTURAL_DISTORTION: 0.78},
        dense_mult={t: 0.90 for t in REAL_TYPES},
        no_prior_mult=0.65, implant_mult=0.55,
        fp_rate=0.35,
        labels=set(),
        version_overrides={"c-3.1": {"sens_mult": {FT.MASS: 0.65}}},
    ),
]


# ---------------------------------------------------------------- helpers

def _pick(rng, d: dict):
    keys = list(d)
    return keys[rng.choice(len(keys), p=np.array(list(d.values())) / sum(d.values()))]


def _choice(rng, seq):
    seq = list(seq)
    return seq[int(rng.integers(len(seq)))]


def _clip01(v: float) -> float:
    return float(min(1.0, max(0.0, v)))


def _rand_loc(rng) -> tuple[float, float]:
    return float(rng.uniform(0.15, 0.85)), float(rng.uniform(0.15, 0.85))


def _label(rng, vp: VendorProfile, true_type: FT) -> FT:
    if true_type not in vp.labels:
        return FT.UNKNOWN
    if rng.random() < vp.mislabel_p:
        return _pick(rng, {t: 1 for t in REAL_TYPES if t != true_type})
    return true_type


def _vendor_output(rng, vp: VendorProfile, exam: Exam, outcome: Outcome, mimic: dict | None) -> AIOutput:
    p = vp.params_on(exam.exam_date)
    marks: list[AIMark] = []
    n = 0
    dense = exam.density in (Density.C, Density.D)

    if outcome.cancer_within_12mo:
        t = outcome.finding_type
        ps = p["sens"][t] * (vp.dense_mult[t] if dense else 1) \
            * (1 if exam.has_prior else vp.no_prior_mult) * (vp.implant_mult if exam.implants else 1)
        if rng.random() < ps:
            views = [v for v in View if rng.random() < 0.85] or [View.CC]
            score = 40 + 58 * rng.beta(3, 2)
            for v in views:
                n += 1
                marks.append(AIMark(
                    mark_id=f"{vp.vendor}-{n}", laterality=outcome.laterality, view=v,
                    x=_clip01(outcome.lesion_x + rng.normal(0, 0.025)),
                    y=_clip01(outcome.lesion_y + rng.normal(0, 0.025)),
                    score=round(float(np.clip(score + rng.normal(0, 3), 0, 100)), 1),
                    finding_type=_label(rng, vp, t),
                ))

    # benign mimic (e.g. fibroadenoma, cyst): vendors and radiologists both tend to flag it
    if mimic and rng.random() < 0.45:
        n += 1
        marks.append(AIMark(
            mark_id=f"{vp.vendor}-{n}", laterality=mimic["lat"], view=_choice(rng, View),
            x=_clip01(mimic["x"] + rng.normal(0, 0.025)), y=_clip01(mimic["y"] + rng.normal(0, 0.025)),
            score=round(float(30 + 60 * rng.beta(2.5, 2.5)), 1),
            finding_type=_label(rng, vp, mimic["type"]),
        ))

    for _ in range(rng.poisson(p["fp_rate"] * (1.3 if dense else 1.0))):
        n += 1
        x, y = _rand_loc(rng)
        marks.append(AIMark(
            mark_id=f"{vp.vendor}-{n}", laterality=_choice(rng, Laterality), view=_choice(rng, View),
            x=x, y=y, score=round(float(15 + 80 * rng.beta(2, 3.5)), 1),
            finding_type=_label(rng, vp, _pick(rng, vp.fp_types)),
        ))

    exam_score = max((m.score for m in marks), default=round(float(5 + 15 * rng.beta(1, 3)), 1))
    return AIOutput(
        exam_id=exam.exam_id, vendor=vp.vendor, model_version=vp.version_on(exam.exam_date),
        exam_score=exam_score, exam_flag=exam_score >= vp.operating_point, marks=marks,
    )


# ---------------------------------------------------------------- world

def simulate(n_patients: int = 8000, seed: int = 7):
    rng = np.random.default_rng(seed)
    exams, outputs, reads, outcomes = [], [], [], []
    readers = [f"r{i:02d}" for i in range(1, 9)]
    ex_i = 0

    for pi in range(n_patients):
        pid = f"P{pi:05d}"
        age0 = int(rng.integers(40, 75))
        density = _pick(rng, DENSITY_P)
        implants = bool(rng.random() < 0.04)
        d = START + timedelta(days=int(rng.integers(0, 365)))
        first = True

        while d <= END:
            ex_i += 1
            exam = Exam(
                exam_id=f"E{ex_i:06d}", patient_id=pid, exam_date=d,
                age=min(110, age0 + (d - START).days // 365), density=density,
                has_prior=(not first) or bool(rng.random() < 0.4), implants=implants,
            )
            cancer = bool(rng.random() < CANCER_RATE)
            mimic = None

            # radiologist + outcome
            dense = density in (Density.C, Density.D)
            if cancer:
                t = _pick(rng, LESION_TYPE_P)
                lat = _choice(rng, Laterality)
                lx, ly = _rand_loc(rng)
                p_rad = (0.72 if dense else 0.88) * {FT.ASYMMETRY: 0.85, FT.ARCHITECTURAL_DISTORTION: 0.80}.get(t, 1.0)
                found = rng.random() < p_rad
                outcome = Outcome(
                    exam_id=exam.exam_id, cancer_within_12mo=True,
                    detection_mode=DetectionMode.SCREEN_DETECTED if found else DetectionMode.INTERVAL,
                    laterality=lat, finding_type=t, lesion_x=lx, lesion_y=ly,
                    days_to_diagnosis=int(rng.integers(10, 46) if found else rng.integers(60, 366)),
                )
                if found:
                    read = RadiologistRead(exam_id=exam.exam_id, reader_id=_choice(rng, readers),
                                           assessment=ScreeningAssessment.BIRADS_0,
                                           findings=[RadiologistFinding(laterality=lat, finding_type=t,
                                                                        x=_clip01(lx + rng.normal(0, 0.03)),
                                                                        y=_clip01(ly + rng.normal(0, 0.03)))])
                else:
                    read = RadiologistRead(exam_id=exam.exam_id, reader_id=_choice(rng, readers),
                                           assessment=ScreeningAssessment.BIRADS_1)
            else:
                outcome = Outcome(exam_id=exam.exam_id, cancer_within_12mo=False)
                if rng.random() < 0.08:
                    lx, ly = _rand_loc(rng)
                    mimic = {"lat": _choice(rng, Laterality), "x": lx, "y": ly, "type": _pick(rng, LESION_TYPE_P)}
                if mimic and rng.random() < 0.40:
                    read = RadiologistRead(exam_id=exam.exam_id, reader_id=_choice(rng, readers),
                                           assessment=ScreeningAssessment.BIRADS_0,
                                           findings=[RadiologistFinding(laterality=mimic["lat"], finding_type=mimic["type"],
                                                                        x=mimic["x"], y=mimic["y"])])
                elif rng.random() < (0.08 if dense else 0.06):
                    x, y = _rand_loc(rng)
                    read = RadiologistRead(exam_id=exam.exam_id, reader_id=_choice(rng, readers),
                                           assessment=ScreeningAssessment.BIRADS_0,
                                           findings=[RadiologistFinding(laterality=_choice(rng, Laterality),
                                                                        finding_type=_pick(rng, LESION_TYPE_P), x=x, y=y)])
                else:
                    read = RadiologistRead(exam_id=exam.exam_id, reader_id=_choice(rng, readers),
                                           assessment=ScreeningAssessment.BIRADS_2 if rng.random() < 0.3
                                           else ScreeningAssessment.BIRADS_1)

            exams.append(exam)
            reads.append(read)
            outcomes.append(outcome)
            outputs.extend(_vendor_output(rng, vp, exam, outcome, mimic) for vp in VENDORS)

            if cancer:
                break  # patient leaves the screening cohort
            first = False
            d = d + timedelta(days=int(365 + rng.integers(-30, 60)))

    return exams, outputs, reads, outcomes


def write(out_dir: Path, exams, outputs, reads, outcomes) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [("exams", exams), ("ai_outputs", outputs), ("reads", reads), ("outcomes", outcomes)]:
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(r.model_dump_json() + "\n")
    (out_dir / "vendor_stories.json").write_text(json.dumps(
        {vp.vendor: vp.story for vp in VENDORS}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--patients", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    exams, outputs, reads, outcomes = simulate(a.patients, a.seed)
    write(Path(a.out), exams, outputs, reads, outcomes)
    n_ca = sum(o.cancer_within_12mo for o in outcomes)
    print(f"{len(exams)} exams, {n_ca} cancers, {len(outputs)} AI outputs -> {a.out}/")


if __name__ == "__main__":
    main()
