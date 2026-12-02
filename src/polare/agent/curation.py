"""Curation: turn the raw record into an outcome-linked ledger.

This is the agent's data-side job. For every exam it
1. reads the free-text screening report into a `StructuredReport`
   (density, history, implants, post-surgical change, findings, BI-RADS as written),
2. reads pathology reports and links each to the screening exam it follows,
   which gives the 12-month `Outcome` (truth is pathology, not the read),
3. fills every registered parameter (core fields, ICD-10 / CPT codes, report phrases),
4. attaches each model's logged marks and labels them hit / not hit once the outcome is known.

Rules do the bulk extraction so the app works offline. `extract_report_llm` runs the
same extraction through the configured LLM for reports the rules cannot handle.

No peeking: nothing dated after `as_of` is used. An exam is `unread` for the last
`worklist_days`, `matured` once `followup_days` have passed, and `awaiting_outcome`
in between. Only matured exams count toward any metric.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from polare.contracts import (
    ExamContext,
    ExamStatus,
    FindingType,
    Parameter,
    ParameterSource,
    ReportFinding,
    StructuredReport,
)
from polare.data import geometry as geo
from polare.data import parameters as P
from polare.data.loaders import World

SCORE_BANDS = [0, 40, 70, 101]
SCORE_LABELS = ["low (<40)", "mid (40-70)", "high (>=70)"]
AGREE_MARGIN = 0.04     # two models "flag the same area" if centers are within the larger radius + this
DEPTH_TOLERANCE = 0.15  # a mark is on the lesion if its depth is within this fraction of the breast
CARRIED = ["density", "family_history", "personal_history", "implants", "post_surgical"]
REPORT_FIELDS = CARRIED + ["has_prior", "assessment", "findings", "extracted_by"]

_SENT = re.compile(r"(?<=[.!?])\s+")
_NEG = re.compile(r"\b(no|not|denies|without|negative for|free of)\b", re.I)
_RELATIVE = re.compile(r"\b(mother|sister|daughter|aunt|grandmother)\b", re.I)
_SURGICAL = re.compile(r"post-?\s?surgical|postoperative|post-?lumpectomy|status post lumpectomy|\bscar\b|"
                       r"mammoplasty|excisional biopsy", re.I)
_NOT_A_FINDING = re.compile(r"^\s*(there (is|are) )?no\b|benign|stable|post-?surgical|postoperative|post-|"
                            r"implant|lymph node|marker", re.I)
_BIRADS = re.compile(r"BI-?RADS(?:\s+category)?\s*:?\s*([0-6])", re.I)
_DENSITY = [("D", re.compile(r"extremely dense", re.I)), ("C", re.compile(r"heterogeneously dense", re.I)),
            ("B", re.compile(r"scattered (areas of )?fibroglandular", re.I)),
            ("A", re.compile(r"almost entirely fat", re.I))]
_TYPES = [(FindingType.ARCHITECTURAL_DISTORTION, re.compile(r"architectural distortion", re.I)),
          (FindingType.CALCIFICATION, re.compile(r"calcification", re.I)),
          (FindingType.ASYMMETRY, re.compile(r"asymmetry", re.I)),
          (FindingType.MASS, re.compile(r"\bmass\b", re.I))]
_SIDE = re.compile(r"\b(left|right) breast", re.I)
_QUADRANT = re.compile(r"\b(upper|lower) (outer|inner) quadrant", re.I)
_DEPTH = re.compile(r"\b(anterior|middle|posterior) depth", re.I)
_MALIGNANT = re.compile(r"carcinoma|malignan|sarcoma", re.I)
_NIPPLE_CM = re.compile(r"(\d+(?:\.\d+)?)\s*cm from the nipple", re.I)


# ---------------------------------------------------------------- text extraction (rules)

def _sections(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        head, sep, body = line.partition(":")
        if sep and head.strip().isupper():
            out[head.strip()] = body.strip()
    return out


def _sentences(text: str) -> list[str]:
    return [s for s in _SENT.split(text) if s.strip()]


def _stated(sentences: list[str], pattern: re.Pattern) -> Optional[bool]:
    """True if a sentence states it, False if a sentence denies it, None if nobody mentions it."""
    for s in sentences:
        m = pattern.search(s)
        if m:
            return not _NEG.search(s[:m.start()])
    return None


def _finding_type(text: str) -> Optional[FindingType]:
    return next((t for t, rx in _TYPES if rx.search(text)), None)


def _site(text: str) -> tuple[Optional[str], Optional[str], Optional[str]]:
    side, quad, depth = _SIDE.search(text), _QUADRANT.search(text), _DEPTH.search(text)
    return (side.group(1)[0].upper() if side else None,
            f"{quad.group(1).lower()} {quad.group(2).lower()}" if quad else None,
            depth.group(1).lower() if depth else None)


def extract_report(exam_id: str, text: str) -> StructuredReport:
    """Rule-based reading of one screening report. Unstated fields stay None."""
    sec = _sections(text)
    history = _sentences(sec.get("CLINICAL HISTORY", ""))
    everything = _sentences(" ".join(sec.values()) or text)

    family = None
    for s in history:
        if re.search(r"family history", s, re.I):
            family = not _NEG.search(s)
            break
        if _RELATIVE.search(s) and re.search(r"breast cancer", s, re.I):
            family = True
            break
    personal = _stated([s for s in history if not re.search(r"family", s, re.I) and not _RELATIVE.search(s)],
                       re.compile(r"history of (left |right |bilateral )?breast cancer", re.I))
    comparison = sec.get("COMPARISON", "")
    has_prior = (None if not comparison
                 else not re.search(r"\b(none|no prior|baseline|not available)\b", comparison, re.I))
    grade = _BIRADS.search(text)

    findings = []
    for s in _sentences(sec.get("FINDINGS", "")):
        kind, (side, quad, depth) = _finding_type(s), _site(s)
        if kind and side and not _NOT_A_FINDING.search(s):
            findings.append(ReportFinding(finding_type=kind, laterality=side, quadrant=quad, depth=depth))

    return StructuredReport(
        exam_id=exam_id,
        density=next((d for d, rx in _DENSITY if rx.search(text)), None),
        has_prior=has_prior, family_history=family, personal_history=personal,
        implants=bool(_stated(everything, re.compile(r"implant", re.I))),
        post_surgical=bool(_stated(everything, _SURGICAL)),
        assessment=int(grade.group(1)) if grade and int(grade.group(1)) <= 2 else None,
        findings=findings, extracted_by="rules",
    )


def extract_pathology(text: str) -> dict:
    """Rule-based reading of one pathology report: is it malignant, where, and what was sampled."""
    sec = _sections(text)
    diagnosis = _sentences(sec.get("FINAL DIAGNOSIS", text))
    malignant = False
    for s in diagnosis:
        m = _MALIGNANT.search(s)
        if m and not _NEG.search(s[:m.start()]):
            malignant = True
            break
    specimen = sec.get("SPECIMEN", text)
    side, quad, _ = _site(specimen)
    cm = _NIPPLE_CM.search(specimen)
    kind = _finding_type(sec.get("CLINICAL INFORMATION", ""))
    return {"malignant": malignant, "path_laterality": side, "path_quadrant": quad,
            "path_depth": geo.depth_from_cm(float(cm.group(1))) if cm else None,
            "path_finding_type": kind.value if kind else None,
            "histology": diagnosis[0].strip() if diagnosis else None}


# ---------------------------------------------------------------- text extraction (LLM, optional)

EXTRACTION_SYSTEM = """You structure screening mammography reports for a quality ledger.
Record only what the report states. Use null when the report does not say. Never infer a value,
never add a finding the radiologist did not describe, and copy the BI-RADS category exactly as written.
Findings are the suspicious findings that prompted recall, not benign or stable observations.
Finish by calling submit_report exactly once."""

EXTRACTION_TOOL = {
    "name": "submit_report",
    "description": "Submit the structured content of the report.",
    "parameters": {"type": "object", "properties": {
        "density": {"type": ["string", "null"], "enum": ["A", "B", "C", "D", None]},
        "has_prior": {"type": ["boolean", "null"]},
        "family_history": {"type": ["boolean", "null"]},
        "personal_history": {"type": ["boolean", "null"]},
        "implants": {"type": ["boolean", "null"]},
        "post_surgical": {"type": ["boolean", "null"]},
        "assessment": {"type": ["integer", "null"], "enum": [0, 1, 2, None]},
        "findings": {"type": "array", "items": {"type": "object", "properties": {
            "finding_type": {"type": "string", "enum": ["mass", "calcification", "asymmetry", "architectural_distortion"]},
            "laterality": {"type": "string", "enum": ["L", "R"]},
            "quadrant": {"type": ["string", "null"],
                         "enum": ["upper outer", "upper inner", "lower outer", "lower inner", None]},
            "depth": {"type": ["string", "null"]}}, "required": ["finding_type", "laterality"]}},
    }, "required": ["density", "assessment", "findings"]},
}


def extract_report_llm(exam_id: str, text: str, client=None, provider: Optional[str] = None,
                       model: Optional[str] = None) -> StructuredReport:
    """Same extraction through the configured LLM. Any problem falls back to the rules."""
    from polare.agent import llm
    provider = provider or llm.provider_name()
    model = model or llm.model_name(provider)
    client = client or llm.make_client(provider)
    if client is None:
        return extract_report(exam_id, text)
    try:
        out = llm.run_tool_loop(provider, client, model, EXTRACTION_SYSTEM, "Report:\n" + text,
                                [EXTRACTION_TOOL], lambda name, args: {}, final_tool="submit_report")
        return StructuredReport(exam_id=exam_id, **(out or {}), extracted_by=f"{provider}:{model}")
    except Exception as e:   # network, auth, schema: never break the pipeline
        print(f"[curation] LLM extraction failed, using rules: {e}")
        return extract_report(exam_id, text)


# ---------------------------------------------------------------- the ledger

@dataclass
class Ledger:
    """The curated record as of one date. All metrics are computed from this, never from raw files."""
    as_of: pd.Timestamp
    followup_days: int
    worklist_days: int
    exams: pd.DataFrame        # one row per exam: status, structured report, parameters, outcome
    marks: pd.DataFrame        # one row per AI mark: exam parameters, score band, agreement, hit
    model_exams: pd.DataFrame  # one row per (matured exam, model that ran on it)
    cancers: pd.DataFrame      # one row per (matured cancer, model that ran on it): found or missed
    pathology: pd.DataFrame    # pathology reports linked to the exam they follow
    parameters: list[Parameter]
    world: World

    @property
    def keys(self) -> list[str]:
        return [p.key for p in self.parameters]

    def exam(self, exam_id: str) -> dict:
        return self.exams.loc[self.exams.exam_id == exam_id].iloc[0].to_dict()

    def context(self, exam_id: str) -> ExamContext:
        """What is known before the exam is read, and where each value came from."""
        row = self.exam(exam_id)
        unread = row["status"] == ExamStatus.UNREAD.value
        prior = row.get("context_from")
        report_source = ("this exam's report" if not unread
                         else f"prior report, {pd.Timestamp(prior).date()}" if pd.notna(prior)
                         else "no earlier report on record")
        source = {ParameterSource.EXAM: "acquisition record", ParameterSource.REPORT: report_source,
                  ParameterSource.ICD10: "ICD-10 codes on record", ParameterSource.CPT: "CPT codes on record"}
        return ExamContext(exam_id=exam_id, attributes={p.key: str(row[p.key]) for p in self.parameters},
                           provenance={p.key: source[p.source] for p in self.parameters})

    def counts(self) -> dict[str, int]:
        s = self.exams["status"].value_counts()
        return {"exams": len(self.exams), "inferences": int(self.world.ai_exams.exam_id.isin(self.exams.exam_id).sum()),
                "marks": len(self.marks), "reports": int((self.exams.status != ExamStatus.UNREAD.value).sum()),
                "pathology": len(self.pathology), "unread": int(s.get(ExamStatus.UNREAD.value, 0)),
                "awaiting": int(s.get(ExamStatus.AWAITING_OUTCOME.value, 0)),
                "matured": int(s.get(ExamStatus.MATURED.value, 0)),
                "cancers": int(self.exams.loc[self.exams.status == ExamStatus.MATURED.value, "cancer"].eq(True).sum())}


def _structure_reports(world: World, exams: pd.DataFrame) -> pd.DataFrame:
    reported = exams.loc[exams.status != ExamStatus.UNREAD.value, ["exam_id"]].merge(world.reports, on="exam_id")
    rows = [extract_report(e, t).model_dump(mode="json") for e, t in zip(reported.exam_id, reported.text)]
    return pd.DataFrame(rows, columns=["exam_id"] + REPORT_FIELDS)


def _carry_forward(exams: pd.DataFrame) -> pd.DataFrame:
    """Unread exams have no report yet: take density and history from the patient's last report."""
    unread = exams.status == ExamStatus.UNREAD.value
    last = exams[~unread].sort_values("exam_date").groupby("patient_id").tail(1).set_index("patient_id")
    exams["context_from"] = pd.NaT
    for col in CARRIED:
        exams.loc[unread, col] = exams.loc[unread, "patient_id"].map(last[col])
    exams.loc[unread, "context_from"] = exams.loc[unread, "patient_id"].map(last["exam_date"])
    # earlier exam in this system means a prior exists; otherwise unknown until the report says
    exams.loc[unread, "has_prior"] = exams.loc[unread, "patient_id"].isin(last.index).map({True: True, False: None})
    return exams


def _link_outcomes(world: World, exams: pd.DataFrame, as_of: pd.Timestamp, followup_days: int):
    """Attach each pathology report to the screening exam it follows (same patient, within follow-up)."""
    path = world.pathology[world.pathology.collected <= as_of].reset_index(drop=True)
    path = pd.concat([path, pd.DataFrame([extract_pathology(t) for t in path.text],
                                         columns=["malignant", "path_laterality", "path_quadrant", "path_depth",
                                                  "path_finding_type", "histology"])], axis=1)
    link = pd.merge_asof(path.sort_values("collected"),
                         exams[["patient_id", "exam_id", "exam_date", "assessment"]].sort_values("exam_date"),
                         left_on="collected", right_on="exam_date", by="patient_id", direction="backward")
    link["days_to_diagnosis"] = (link.collected - link.exam_date).dt.days
    link = link[link.days_to_diagnosis.between(0, followup_days)]
    cancer = link[link.malignant.astype(bool)].sort_values("collected").groupby("exam_id").head(1).set_index("exam_id")

    matured = exams.status == ExamStatus.MATURED.value
    has_cancer = exams.exam_id.isin(cancer.index)
    exams["cancer"] = np.where(has_cancer, True, np.where(matured, False, None))
    for src, dst in [("path_laterality", "ca_laterality"), ("path_quadrant", "ca_quadrant"),
                     ("path_depth", "ca_depth"), ("path_finding_type", "ca_type"), ("histology", "histology"),
                     ("days_to_diagnosis", "days_to_diagnosis"), ("accession", "accession")]:
        exams[dst] = exams.exam_id.map(cancer[src])
    recalled = exams.assessment == 0
    exams["detection_mode"] = np.where(~has_cancer, None, np.where(recalled, "screen_detected", "interval"))
    return exams, link


def _annotate_marks(world: World, exams: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    cols = ["exam_id", "exam_date", "status", "cancer", "ca_laterality", "ca_quadrant", "ca_depth"] + keys
    m = world.marks.merge(exams[cols], on="exam_id")
    m["score_band"] = pd.cut(m["score"], SCORE_BANDS, labels=SCORE_LABELS, right=False).astype(str)

    # agreement: did another model flag the same area on the same view
    key = ["exam_id", "laterality", "view"]
    pairs = m[key + ["model_id", "mark_id", "x", "y", "radius"]].merge(
        m[key + ["model_id", "x", "y", "radius"]], on=key, suffixes=("", "_o"))
    pairs = pairs[pairs.model_id != pairs.model_id_o]
    near = np.hypot(pairs.x - pairs.x_o, pairs.y - pairs.y_o) <= np.maximum(pairs.radius, pairs.radius_o) + AGREE_MARGIN
    both = set(map(tuple, pairs.loc[near, ["exam_id", "model_id", "mark_id"]].to_numpy()))
    n_models = world.ai_exams.groupby("exam_id")["model_id"].nunique()
    ran_together = m.exam_id.map(n_models).to_numpy() > 1
    flagged = np.array([(e, mo, mk) in both for e, mo, mk in zip(m.exam_id, m.model_id, m.mark_id)], dtype=bool)
    m["agreement"] = np.where(flagged, "both", np.where(ran_together, "only", "single"))

    # hit: same breast, the half of the breast this view can show matches the pathology site, and
    # the depth agrees. Location in reports is coarse, so this is deliberately not pixel-exact.
    half = np.array([geo.mark_half(v, y) for v, y in zip(m.view, m.y)])
    depth = np.array([geo.depth_fraction(v, x, y) for v, x, y in zip(m.view, m.x, m.y)])
    truth_depth = pd.to_numeric(m.ca_depth, errors="coerce").to_numpy(dtype=float)
    depth_ok = np.isnan(truth_depth) | (np.abs(depth - truth_depth) <= DEPTH_TOLERANCE)
    quad = m.ca_quadrant.fillna("").astype(str)
    want = np.where(m.view == "CC", np.where(quad.str.contains("outer"), "outer", "inner"),
                    np.where(quad.str.contains("upper"), "upper", "lower"))
    place_ok = (half == want) | (half == "central") | (quad == "").to_numpy()
    m["hit"] = m.cancer.eq(True).to_numpy() & (m.laterality == m.ca_laterality).to_numpy() & place_ok & depth_ok
    m["matured"] = (m.status == ExamStatus.MATURED.value).to_numpy()
    return m


def curate(world: World, as_of=None, parameters: Optional[list[Parameter]] = None,
           followup_days: int = 365, worklist_days: int = 14) -> Ledger:
    as_of = pd.Timestamp(as_of) if as_of is not None else world.last_exam_date
    params = parameters if parameters is not None else P.all_parameters(P.load_custom(world.data_dir))

    exams = world.exams[world.exams.exam_date <= as_of].copy()
    exams["status"] = np.where(exams.exam_date > as_of - pd.Timedelta(days=worklist_days), ExamStatus.UNREAD.value,
                               np.where(exams.exam_date <= as_of - pd.Timedelta(days=followup_days),
                                        ExamStatus.MATURED.value, ExamStatus.AWAITING_OUTCOME.value))
    exams = exams.merge(_structure_reports(world, exams), on="exam_id", how="left")
    exams = _carry_forward(exams)
    exams, links = _link_outcomes(world, exams, as_of, followup_days)

    core = P.core_attributes(exams)   # every core parameter as a label: 'C', 'yes', 'unknown', ...
    for key in core.columns:
        exams[key] = core[key]
    reports_on_record = world.reports[world.reports.exam_id.isin(exams.loc[exams.status != ExamStatus.UNREAD.value, "exam_id"])]
    codes = world.codes[world.codes.recorded <= as_of]
    for p in params:
        if not p.builtin:
            exams[p.key] = P.custom_attribute(p, exams, codes, reports_on_record)

    keys = [p.key for p in params]
    marks = _annotate_marks(world, exams, keys)
    matured = exams[exams.status == ExamStatus.MATURED.value]
    ai = world.ai_exams[["exam_id", "model_id", "model_version", "exam_score", "exam_flag"]]
    model_exams = matured[["exam_id", "exam_date", "cancer"] + keys].merge(ai, on="exam_id")
    cancers = matured.loc[matured.cancer.eq(True), ["exam_id", "exam_date", "ca_type", "detection_mode"] + keys] \
        .rename(columns={"ca_type": "finding_type"}).merge(ai, on="exam_id")
    found = set(map(tuple, marks.loc[marks.hit, ["exam_id", "model_id"]].drop_duplicates().to_numpy()))
    cancers["found"] = [(e, mo) in found for e, mo in zip(cancers.exam_id, cancers.model_id)]

    return Ledger(as_of=as_of, followup_days=followup_days, worklist_days=worklist_days, exams=exams, marks=marks,
                  model_exams=model_exams, cancers=cancers, pathology=links, parameters=params, world=world)
