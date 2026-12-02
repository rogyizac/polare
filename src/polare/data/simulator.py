"""Small synthetic screening cohort with two placeholder AI models.

It writes only what a real site would already have, so the rest of Polare can be
built before real data and real model outputs are connected:

  exams.jsonl       acquisition records (age, scanner, compression)
  ai_outputs.jsonl  inference log: per exam and model, a score and marked regions
  reports.jsonl     free-text screening reports (density, history, findings, BI-RADS)
  pathology.jsonl   free-text pathology reports for biopsied findings
  codes.jsonl       ICD-10 / CPT history per patient
  sim_truth.jsonl   answer key: used by tests, the synthetic image renderer and the
                    "reveal outcome" demo toggle. The pipeline never reads it.

Each model has deliberate strengths and weaknesses (`BEHAVIORS`). The curation and
analysis steps should rediscover them from the files above alone: that is the demo.

Everything here is synthetic. No PHI, no real model performance.

Simplifications (say them out loud if a judge asks):
- Cancer prevalence is enriched (about 2% of screens against about 0.5% in practice)
  so subgroups have usable sample sizes in a small cohort.
- Cancers missed by the radiologist all present as interval cancers within 12 months.
- Report and pathology text comes from templates, so rule-based extraction is easy here.

Run: python -m polare.data.simulator --out data --patients 6000 --seed 7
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
    CodeEvent,
    Density,
    Exam,
    Laterality,
    ModelSpec,
    ParameterSource,
    PathologyReport,
    Report,
    View,
)
from polare.contracts import FindingType as FT
from polare.data import geometry as geo
from polare.data.models import MODELS, version_on

START, END = date(2023, 1, 1), date(2026, 12, 1)
BASE_CANCER_RATE = 0.016  # before risk factors; about 2% on average (enriched)
LESION_TYPE_P = {FT.MASS: 0.45, FT.CALCIFICATION: 0.30, FT.ASYMMETRY: 0.10, FT.ARCHITECTURAL_DISTORTION: 0.15}
DENSITY_P_YOUNG = {Density.A: 0.06, Density.B: 0.34, Density.C: 0.46, Density.D: 0.14}
DENSITY_P_OLD = {Density.A: 0.14, Density.B: 0.46, Density.C: 0.34, Density.D: 0.06}
SCANNER_P = {"scanner_1": 0.55, "scanner_2": 0.30, "scanner_3": 0.15}
REAL_TYPES = list(LESION_TYPE_P)
NOISE_ICD = ["I10", "E11.9", "E78.5", "M81.0", "K21.9", "J45.909", "F41.1", "E03.9"]


# ---------------------------------------------------------------- simulated model behavior

@dataclass
class Behavior:
    """How a placeholder model behaves in the simulation. Multipliers are keyed by a
    condition of the exam and are either one number or a number per finding type."""
    model_id: str
    stories: list[str]                              # what the pipeline should rediscover
    sens: dict[FT, float]                           # P(mark the cancer) by true lesion type
    sens_mult: dict[str, object] = field(default_factory=dict)
    fp_rate: float = 0.3                            # mean false marks per exam (Poisson)
    fp_types: dict[FT, float] = field(default_factory=lambda: {FT.UNKNOWN: 1.0})
    fp_mult: dict[str, object] = field(default_factory=dict)
    site_fp: dict[str, dict[FT, float]] = field(default_factory=dict)  # scar / clip / hs -> rate by type
    version_overrides: dict[str, dict] = field(default_factory=dict)
    labels: bool = True                             # names the finding type
    mislabel_p: float = 0.0
    mimic_p: float = 0.45                           # P(mark a benign look-alike)
    views_p: float = 0.85                           # P(a detected cancer is marked on each view)
    radius: tuple[float, float] = (0.035, 0.06)
    jitter: float = 0.02                            # localization error
    operating_point: float = 50.0


BEHAVIORS: dict[str, Behavior] = {
    "model_a": Behavior(
        model_id="model_a",
        stories=[
            "Mass marks with a high score are reliable.",
            "Calcification marks in dense breasts are mostly false alarms.",
            "Finds asymmetry and architectural distortion much less often in dense breasts.",
            "Places architectural-distortion marks on surgical scars.",
            "Version a-1.2 (June 2025) halved false calcification marks.",
            "Hidden until the parameter is added: false marks with hidradenitis suppurativa and on biopsy markers.",
        ],
        sens={FT.MASS: 0.90, FT.CALCIFICATION: 0.93, FT.ASYMMETRY: 0.76, FT.ARCHITECTURAL_DISTORTION: 0.80},
        sens_mult={"dense": {FT.MASS: 0.94, FT.CALCIFICATION: 0.97, FT.ASYMMETRY: 0.50,
                             FT.ARCHITECTURAL_DISTORTION: 0.45},
                   "no_prior": 0.95, "implants": 0.85},
        fp_rate=0.34,
        fp_types={FT.MASS: 0.35, FT.CALCIFICATION: 0.33, FT.ASYMMETRY: 0.20, FT.ARCHITECTURAL_DISTORTION: 0.12},
        fp_mult={"dense": {FT.CALCIFICATION: 3.4, FT.MASS: 1.1, FT.ASYMMETRY: 1.2},
                 "age70": {FT.CALCIFICATION: 1.5},
                 "no_prior": {FT.ASYMMETRY: 1.8, FT.MASS: 1.3}},
        site_fp={"scar": {FT.ARCHITECTURAL_DISTORTION: 0.45, FT.MASS: 0.06},
                 "clip": {FT.CALCIFICATION: 0.28},
                 "hs": {FT.MASS: 0.50, FT.ASYMMETRY: 0.30}},
        version_overrides={"a-1.2": {"fp_mult": {FT.CALCIFICATION: 0.5}}},
        labels=True, mislabel_p=0.08,
    ),
    "model_b": Behavior(
        model_id="model_b",
        stories=[
            "Misses many calcifications (true lesion type is known only after the report).",
            "Many false hot spots and lower sensitivity with implants.",
            "More false hot spots on scanner_3.",
            "A hot spot that Model A also marks is far more reliable than either alone.",
        ],
        sens={FT.MASS: 0.91, FT.CALCIFICATION: 0.56, FT.ASYMMETRY: 0.84, FT.ARCHITECTURAL_DISTORTION: 0.85},
        sens_mult={"dense": 0.90, "implants": 0.55, "scanner_3": 0.85},
        fp_rate=0.40,
        fp_mult={"implants": 3.0, "scanner_3": 2.2, "dense": 1.15},
        site_fp={"scar": {FT.UNKNOWN: 0.30}, "clip": {FT.UNKNOWN: 0.04}, "hs": {FT.UNKNOWN: 0.22}},
        labels=False, mimic_p=0.40, views_p=0.65, radius=(0.09, 0.15), jitter=0.045,
    ),
}


# ---------------------------------------------------------------- small helpers

def _pick(rng, d: dict):
    keys = list(d)
    return keys[int(rng.choice(len(keys), p=np.array(list(d.values())) / sum(d.values())))]


def _choice(rng, seq):
    seq = list(seq)
    return seq[int(rng.integers(len(seq)))]


def _mult(table: dict, cond: dict, t: FT) -> float:
    m = 1.0
    for key, val in table.items():
        if cond.get(key):
            m *= val.get(t, 1.0) if isinstance(val, dict) else float(val)
    return m


def _side(lat) -> str:
    return "left" if Laterality(lat) == Laterality.L else "right"


# ---------------------------------------------------------------- AI inference

def _mark(rng, beh: Behavior, n: int, lat, view, site: dict, score: float, true_type: FT, jitter=None) -> AIMark:
    j = beh.jitter if jitter is None else jitter
    y0 = site["y_cc"] if view == View.CC else site["y_mlo"]
    lo, hi = (0.08, 0.92) if view == View.CC else (0.12, 0.94)
    y = float(np.clip(y0 + rng.normal(0, j), lo, hi))
    x = geo.place(view, y, float(np.clip(site["t"] + rng.normal(0, 1.2 * j), 0.05, 0.95)))
    label = FT.UNKNOWN
    if beh.labels:
        label = true_type
        if rng.random() < beh.mislabel_p:
            label = _choice(rng, [t for t in REAL_TYPES if t != true_type])
    return AIMark(mark_id=f"{beh.model_id}-{n}", laterality=lat, view=view, x=round(x, 4), y=round(y, 4),
                  radius=round(float(rng.uniform(*beh.radius)), 3),
                  score=round(float(np.clip(score, 1, 99)), 1), finding_type=label)


def _inference(rng, beh: Behavior, spec: ModelSpec, exam: Exam, cond: dict, truth: dict, patient: dict):
    version = version_on(spec, exam.exam_date)
    if version is None:   # model not deployed yet on this date
        return None
    ov = beh.version_overrides.get(version, {})
    marks: list[AIMark] = []

    if truth["cancer"]:
        t = FT(truth["finding_type"])
        p = beh.sens[t] * _mult(beh.sens_mult, cond, t) * ov.get("sens_mult", {}).get(t, 1.0)
        if rng.random() < min(p, 0.99):
            views = [v for v in View if rng.random() < beh.views_p] or [_choice(rng, View)]
            base = 45 + 53 * rng.beta(3, 2)
            for v in views:
                marks.append(_mark(rng, beh, len(marks) + 1, truth["laterality"], v, truth["site"],
                                   base + rng.normal(0, 3), t))

    mimic = truth["mimic"]   # benign look-alike: both models and the radiologist tend to flag it
    if mimic and rng.random() < beh.mimic_p:
        marks.append(_mark(rng, beh, len(marks) + 1, mimic["laterality"], _choice(rng, View), mimic["site"],
                           30 + 60 * rng.beta(2.5, 2.5), FT(mimic["finding_type"])))

    for t, weight in beh.fp_types.items():   # background false marks
        rate = beh.fp_rate * weight * _mult(beh.fp_mult, cond, t) * ov.get("fp_mult", {}).get(t, 1.0)
        for _ in range(rng.poisson(rate)):
            marks.append(_mark(rng, beh, len(marks) + 1, _choice(rng, Laterality), _choice(rng, View),
                               geo.sample_site(rng), 12 + 75 * rng.beta(2, 4.2), t, jitter=0.0))

    for source in ("scar", "clip", "hs"):    # false marks tied to a fixed site in this patient
        place = patient.get(source)
        if not place:
            continue
        for t, rate in beh.site_fp.get(source, {}).items():
            for _ in range(rng.poisson(rate)):
                view = View.MLO if source == "hs" else _choice(rng, View)
                marks.append(_mark(rng, beh, len(marks) + 1, place["laterality"], view, place["site"],
                                   20 + 65 * rng.beta(2.2, 3), t))

    exam_score = max((m.score for m in marks), default=round(float(3 + 22 * rng.beta(1, 3)), 1))
    return AIOutput(exam_id=exam.exam_id, model_id=beh.model_id, model_version=version, exam_score=exam_score,
                    exam_flag=exam_score >= beh.operating_point, localization=spec.localization, marks=marks)


# ---------------------------------------------------------------- report and pathology text

DENSITY_TEXT = {
    Density.A: ["The breasts are almost entirely fatty.", "Breast composition: almost entirely fatty (category A)."],
    Density.B: ["There are scattered areas of fibroglandular density.",
                "Scattered fibroglandular densities (category B)."],
    Density.C: ["The breasts are heterogeneously dense, which may obscure small masses.",
                "Heterogeneously dense breast tissue (category C)."],
    Density.D: ["The breasts are extremely dense, which lowers the sensitivity of mammography.",
                "Extremely dense breast tissue (category D)."],
}
FAMILY_YES = ["Family history of breast cancer in her mother.", "Mother diagnosed with breast cancer at age 54.",
              "Family history of breast cancer (sister).", "Positive family history of breast cancer."]
FAMILY_NO = ["No family history of breast cancer.", "No known family history of breast or ovarian cancer.",
             "Denies family history of breast cancer."]
NEGATIVE = ["No suspicious mass, calcifications, or architectural distortion.",
            "There are no suspicious masses, suspicious calcifications, or areas of architectural distortion."]
BENIGN = ["Benign-appearing calcifications are present bilaterally.", "Scattered benign vascular calcifications.",
          "Stable benign-appearing mass in the {side} breast, consistent with a fibroadenoma.",
          "Stable intramammary lymph node in the {side} breast."]
BIRADS = {0: ["BI-RADS 0: Incomplete. Additional imaging evaluation is needed.",
              "ASSESSMENT: BI-RADS category 0, incomplete."],
          1: ["BI-RADS 1: Negative.", "ASSESSMENT: BI-RADS category 1, negative."],
          2: ["BI-RADS 2: Benign.", "ASSESSMENT: BI-RADS category 2, benign."]}
MALIGNANT_DX = {
    "invasive": ["Invasive ductal carcinoma, Nottingham grade {g}.", "Invasive lobular carcinoma, grade 2.",
                 "Invasive carcinoma with ductal and lobular features, grade {g}."],
    "dcis": ["Ductal carcinoma in situ, {n} nuclear grade, with associated microcalcifications.",
             "Ductal carcinoma in situ, {n} nuclear grade. No invasive carcinoma identified."],
}
BENIGN_DX = ["Fibroadenoma. Negative for atypia or malignancy.",
             "Fibrocystic changes with usual ductal hyperplasia. No malignancy identified.",
             "Benign breast tissue with stromal fibrosis and microcalcifications. Negative for carcinoma.",
             "Sclerosing adenosis. No atypia. No invasive carcinoma or ductal carcinoma in situ identified.",
             "Fat necrosis. No evidence of malignancy."]


def _where(rng, lat, site: dict) -> str:
    quad, depth, side = geo.site_quadrant(site).value, geo.site_depth(site), _side(lat)
    return _choice(rng, [f"in the {side} breast, {quad} quadrant, {depth} depth",
                         f"in the {quad} quadrant of the {side} breast at {depth} depth"])


def _finding_sentence(rng, f: dict) -> str:
    where, t = _where(rng, f["laterality"], f["site"]), FT(f["finding_type"])
    size = int(rng.integers(5, 22))
    if t == FT.MASS:
        shape, margin = _choice(rng, ["irregular", "oval", "round"]), _choice(rng, ["spiculated", "indistinct", "obscured"])
        return _choice(rng, [f"There is a {size} mm {shape} mass with {margin} margins {where}.",
                             f"New {size} mm {shape} mass {where}."])
    if t == FT.CALCIFICATION:
        morph, dist = _choice(rng, ["fine pleomorphic", "amorphous", "coarse heterogeneous"]), _choice(rng, ["grouped", "segmental", "linear"])
        return _choice(rng, [f"There are {morph} calcifications in a {dist} distribution {where}.",
                             f"New {dist} {morph} calcifications {where}."])
    if t == FT.ASYMMETRY:
        return _choice(rng, [f"There is a focal asymmetry {where}.", f"Developing asymmetry {where}."])
    return _choice(rng, [f"There is an area of architectural distortion {where}.",
                         f"Possible architectural distortion {where}."])


def _report_text(rng, exam: Exam, patient: dict, cond: dict, read: dict, comparison: str | None) -> str:
    history = [f"{exam.age}-year-old woman for annual screening mammography."]
    history.append(_choice(rng, FAMILY_YES if patient["family_history"] else FAMILY_NO))
    if patient["personal_history"]:
        side = _side(patient["scar"]["laterality"]) if patient.get("scar") else "left"
        history.append(_choice(rng, [f"Personal history of {side} breast cancer treated with lumpectomy and radiation.",
                                     f"History of {side} breast cancer, status post lumpectomy."]))
    else:
        history.append("No personal history of breast cancer.")
    comp = (_choice(rng, [f"Screening mammogram dated {comparison}.", f"Prior mammograms including {comparison}."])
            if comparison else
            (_choice(rng, ["Prior outside mammograms.", "Outside screening mammograms from a prior year."])
             if not cond["no_prior"] else _choice(rng, ["None. Baseline examination.", "No prior studies available."])))
    technique = "Standard CC and MLO views of both breasts."
    findings: list[str] = []
    if patient["implants"]:
        technique += " Implant-displaced views were also obtained."
        findings.append(_choice(rng, ["Bilateral retropectoral silicone implants are present.",
                                      "Bilateral subglandular saline implants are noted."]))
    scar = patient.get("scar")
    if scar:
        side, quad = _side(scar["laterality"]), geo.site_quadrant(scar["site"]).value
        findings.append({"lumpectomy": _choice(rng, [f"Post-lumpectomy changes in the {side} breast are stable.",
                                                      f"Stable postsurgical scar in the {side} breast, {quad} quadrant."]),
                         "excision": f"Postsurgical changes from prior excisional biopsy in the {side} breast.",
                         "reduction": "Postoperative changes of bilateral reduction mammoplasty."}[scar["kind"]])
    if patient.get("clip"):
        findings.append(f"A biopsy marker clip is present in the {_side(patient['clip']['laterality'])} breast.")
    if read["findings"]:
        findings.extend(_finding_sentence(rng, f) for f in read["findings"])
    elif read["assessment"] == 2:
        findings.append(_choice(rng, BENIGN).format(side=_choice(rng, ["left", "right"])))
    else:
        findings.append(_choice(rng, NEGATIVE))
    recall_side = _side(read["findings"][0]["laterality"]) if read["findings"] else ""
    recommendation = (f"Diagnostic mammogram and possible ultrasound of the {recall_side} breast."
                      if read["assessment"] == 0 else "Routine screening mammogram in 1 year.")
    return "\n".join([
        "SCREENING MAMMOGRAM, BILATERAL",
        "CLINICAL HISTORY: " + " ".join(history),
        "COMPARISON: " + comp,
        "TECHNIQUE: " + technique,
        "BREAST COMPOSITION: " + _choice(rng, DENSITY_TEXT[Density(cond["density"])]),
        "FINDINGS: " + " ".join(findings),
        "IMPRESSION: " + _choice(rng, BIRADS[read["assessment"]]),
        "RECOMMENDATION: " + recommendation,
    ])


def _pathology_text(rng, accession: str, lat, site: dict, t: FT, malignant: bool, interval: bool) -> str:
    side, quad = _side(lat).capitalize(), geo.site_quadrant(site).value
    guidance = "Stereotactic" if t in (FT.CALCIFICATION, FT.ARCHITECTURAL_DISTORTION) else "Ultrasound"
    clinical = {FT.MASS: f"{int(rng.integers(6, 24))} mm irregular mass on mammography.",
                FT.CALCIFICATION: "Grouped fine pleomorphic calcifications on mammography.",
                FT.ASYMMETRY: "Focal asymmetry with a sonographic correlate.",
                FT.ARCHITECTURAL_DISTORTION: "Architectural distortion on mammography."}[t]
    if interval:
        clinical = "Symptomatic presentation between screens. Diagnostic work-up: " + clinical
    if malignant:
        kind = "dcis" if (t == FT.CALCIFICATION and rng.random() < 0.7) else "invasive"
        dx = _choice(rng, MALIGNANT_DX[kind]).format(g=int(rng.integers(1, 4)),
                                                      n=_choice(rng, ["low", "intermediate", "high"]))
    else:
        dx = _choice(rng, BENIGN_DX)
    return "\n".join([
        "SURGICAL PATHOLOGY REPORT",
        f"ACCESSION: {accession}",
        f"SPECIMEN: {side} breast, {quad} quadrant, {geo.nipple_cm(site['t'])} cm from the nipple, "
        f"{guidance.lower()}-guided core needle biopsy.",
        "CLINICAL INFORMATION: " + clinical,
        "FINAL DIAGNOSIS: " + dx,
    ])


# ---------------------------------------------------------------- patients and reads

def _new_patient(rng, i: int) -> dict:
    age0 = int(rng.integers(40, 75))
    p = {"patient_id": f"P{i:05d}", "age0": age0,
         "density": _pick(rng, DENSITY_P_YOUNG if age0 < 55 else DENSITY_P_OLD),
         "implants": bool(rng.random() < 0.04), "family_history": bool(rng.random() < 0.14),
         "personal_history": bool(rng.random() < 0.04), "scanner": _pick(rng, SCANNER_P),
         "ovarian": bool(rng.random() < 0.007), "brca": bool(rng.random() < 0.005),
         "scar": None, "clip": None, "hs": None, "first_prior": bool(rng.random() < 0.6)}
    kind = None
    if p["personal_history"] and rng.random() < 0.85:
        kind = "lumpectomy"
    elif rng.random() < 0.035:
        kind = "excision"
    elif rng.random() < 0.02:
        kind = "reduction"
    if kind:
        p["scar"] = {"kind": kind, "laterality": _choice(rng, Laterality), "site": geo.sample_site(rng)}
    if rng.random() < 0.06:
        p["clip"] = {"laterality": _choice(rng, Laterality), "site": geo.sample_site(rng)}
    if rng.random() < 0.018:
        p["hs"] = {"laterality": _choice(rng, Laterality), "site": geo.sample_site(rng, axillary=True)}
    return p


def _history_codes(rng, p: dict, first_exam: date) -> list[CodeEvent]:
    """Codes already on the record before the first exam in this cohort."""
    def ev(system, code):
        when = first_exam - timedelta(days=int(rng.integers(30, 3000)))
        return CodeEvent(patient_id=p["patient_id"], system=system, code=code, recorded=when)
    icd, cpt, out = ParameterSource.ICD10, ParameterSource.CPT, []
    if p["family_history"] and rng.random() < 0.7:
        out.append(ev(icd, "Z80.3"))
    if p["personal_history"]:
        out.append(ev(icd, "Z85.3"))
    if p["implants"]:
        out += [ev(icd, "Z98.82")] if rng.random() < 0.8 else []
        out.append(ev(cpt, "19325"))
    if p["scar"]:
        out.append(ev(cpt, {"lumpectomy": "19301", "excision": "19120", "reduction": "19318"}[p["scar"]["kind"]]))
    if p["clip"]:
        out.append(ev(cpt, _choice(rng, ["19081", "19083"])))
    if p["hs"]:
        out.append(ev(icd, "L73.2"))
    if p["ovarian"]:
        out.append(ev(icd, "Z85.43"))
    if p["brca"]:
        out.append(ev(icd, "Z15.01"))
    out += [ev(icd, c) for c in NOISE_ICD if rng.random() < 0.12]
    return out


def _cancer_risk(p: dict, age: int, dense: bool) -> float:
    r = BASE_CANCER_RATE
    r *= 1.6 if p["family_history"] else 1.0
    r *= 2.2 if p["personal_history"] else 1.0
    r *= 3.0 if p["ovarian"] else 1.0
    r *= 4.0 if p["brca"] else 1.0
    r *= 1.2 if age >= 60 else 1.0
    r *= 1.25 if dense else 1.0
    return min(r, 0.2)


def _truth_and_read(rng, p: dict, cond: dict, age: int) -> tuple[dict, dict]:
    """The hidden state of one exam and the radiologist's read of it."""
    dense = cond["dense"]
    truth = {"cancer": bool(rng.random() < _cancer_risk(p, age, dense)), "finding_type": None, "laterality": None,
             "site": None, "detection_mode": None, "days_to_diagnosis": None, "mimic": None}
    if truth["cancer"]:
        t, lat, site = _pick(rng, LESION_TYPE_P), _choice(rng, Laterality), geo.sample_site(rng)
        p_read = (0.72 if dense else 0.88) * {FT.ASYMMETRY: 0.85, FT.ARCHITECTURAL_DISTORTION: 0.80}.get(t, 1.0)
        found = bool(rng.random() < p_read)
        truth.update(finding_type=t.value, laterality=lat.value, site=site,
                     detection_mode="screen_detected" if found else "interval",
                     days_to_diagnosis=int(rng.integers(10, 46) if found else rng.integers(60, 366)))
        finding = {"finding_type": t.value, "laterality": lat.value, "site": site}
        read = ({"assessment": 0, "findings": [finding]} if found
                else {"assessment": 2 if rng.random() < 0.25 else 1, "findings": []})
        return truth, read

    if rng.random() < 0.08:
        truth["mimic"] = {"finding_type": _pick(rng, LESION_TYPE_P).value, "laterality": _choice(rng, Laterality).value,
                          "site": geo.sample_site(rng)}
    if truth["mimic"] and rng.random() < 0.40:
        return truth, {"assessment": 0, "findings": [dict(truth["mimic"])]}
    if rng.random() < 0.06 + (0.02 if dense else 0) + (0.04 if cond["no_prior"] else 0):
        return truth, {"assessment": 0, "findings": [{"finding_type": _pick(rng, LESION_TYPE_P).value,
                                                      "laterality": _choice(rng, Laterality).value,
                                                      "site": geo.sample_site(rng)}]}
    return truth, {"assessment": 2 if rng.random() < 0.3 else 1, "findings": []}


# ---------------------------------------------------------------- world

@dataclass
class SimWorld:
    exams: list[Exam] = field(default_factory=list)
    outputs: list[AIOutput] = field(default_factory=list)
    reports: list[Report] = field(default_factory=list)
    pathology: list[PathologyReport] = field(default_factory=list)
    codes: list[CodeEvent] = field(default_factory=list)
    truth: list[dict] = field(default_factory=list)


def simulate(n_patients: int = 6000, seed: int = 7) -> SimWorld:
    rng = np.random.default_rng(seed)
    w = SimWorld()
    icd, cpt = ParameterSource.ICD10, ParameterSource.CPT
    n_exam = n_path = 0

    for pi in range(n_patients):
        p = _new_patient(rng, pi)
        pid, day, first, last_date = p["patient_id"], START + timedelta(days=int(rng.integers(0, 365))), True, None
        w.codes += _history_codes(rng, p, day)

        while day <= END:
            n_exam += 1
            age = min(110, p["age0"] + (day - START).days // 365)
            if not first and rng.random() < 0.04 and p["density"] != Density.A:   # tissue involutes with age
                p["density"] = Density("ABCD"["ABCD".index(p["density"].value) - 1])
            dense = p["density"] in (Density.C, Density.D)
            thickness = float(np.clip(rng.normal(60 - (6 if dense else 0), 11), 20, 110))
            exam = Exam(exam_id=f"E{n_exam:06d}", patient_id=pid, exam_date=day, age=age, scanner=p["scanner"],
                        compression_mm=round(thickness, 1))
            cond = {"dense": dense, "density": p["density"].value, "no_prior": first and not p["first_prior"],
                    "implants": p["implants"], "age70": age >= 70, "scanner_3": p["scanner"] == "scanner_3"}

            truth, read = _truth_and_read(rng, p, cond, age)
            w.exams.append(exam)
            w.reports.append(Report(exam_id=exam.exam_id, text=_report_text(
                rng, exam, p, cond, read, last_date.isoformat() if last_date else None)))
            for spec in MODELS:
                out = _inference(rng, BEHAVIORS[spec.model_id], spec, exam, cond, truth, p)
                if out is not None:
                    w.outputs.append(out)
            w.codes += [CodeEvent(patient_id=pid, system=icd, code="Z12.31", recorded=day),
                        CodeEvent(patient_id=pid, system=cpt, code="77067", recorded=day)]
            w.truth.append({"exam_id": exam.exam_id, **truth, "density": p["density"].value,
                            "implants": p["implants"], "scar": p["scar"], "clip": p["clip"], "hs": p["hs"]})

            biopsy = None   # (laterality, site, type, malignant, interval, days after the exam)
            if truth["cancer"]:
                biopsy = (truth["laterality"], truth["site"], FT(truth["finding_type"]), True,
                          truth["detection_mode"] == "interval", truth["days_to_diagnosis"])
            elif read["assessment"] == 0 and rng.random() < 0.25:
                f = read["findings"][0]
                biopsy = (f["laterality"], f["site"], FT(f["finding_type"]), False, False, int(rng.integers(7, 31)))
            if biopsy:
                lat, site, t, malignant, interval, days = biopsy
                n_path += 1
                when, acc = day + timedelta(days=days), f"S{day.year % 100}-{n_path:05d}"
                w.pathology.append(PathologyReport(accession=acc, patient_id=pid, collected=when,
                                                   text=_pathology_text(rng, acc, lat, site, t, malignant, interval)))
                w.codes.append(CodeEvent(patient_id=pid, system=cpt, recorded=when,
                                         code="19081" if t in (FT.CALCIFICATION, FT.ARCHITECTURAL_DISTORTION) else "19083"))
                if malignant:
                    w.codes.append(CodeEvent(patient_id=pid, system=icd, recorded=when,
                                             code="C50.912" if lat == "L" else "C50.911"))
                    break   # the patient leaves the screening cohort
                p["clip"] = {"laterality": Laterality(lat), "site": site}   # a marker is left at the biopsy site

            first, last_date = False, day
            day = day + timedelta(days=int(365 + rng.integers(-30, 60)))

    return w


def write(out_dir: Path | str, w: SimWorld) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("exams", w.exams), ("ai_outputs", w.outputs), ("reports", w.reports),
                       ("pathology", w.pathology), ("codes", w.codes)]:
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(r.model_dump_json() + "\n")
    with open(out / "sim_truth.jsonl", "w") as f:
        for t in w.truth:
            f.write(json.dumps(t, default=lambda o: getattr(o, "value", str(o))) + "\n")
    (out / "sim_stories.json").write_text(json.dumps({m: b.stories for m, b in BEHAVIORS.items()}, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="data")
    ap.add_argument("--patients", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    w = simulate(a.patients, a.seed)
    write(Path(a.out), w)
    n_ca = sum(t["cancer"] for t in w.truth)
    print(f"{len(w.exams)} exams, {n_ca} cancers, {len(w.outputs)} AI inferences, {len(w.reports)} reports, "
          f"{len(w.pathology)} pathology reports, {len(w.codes)} codes -> {a.out}/")


if __name__ == "__main__":
    main()
