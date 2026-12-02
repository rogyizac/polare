"""Parameter registry: the dimensions subgroup analysis can stratify on.

Core parameters read a field the curation step already extracts. Custom parameters
are added at run time (Parameters page) and are defined by ICD-10 codes, CPT codes
or report phrases, so the data model can grow without code changes: a new parameter
becomes a new column on every exam and a new row in every model's subgroup table.

Custom parameters are local state in data/custom_parameters.json (gitignored).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from polare.contracts import Parameter
from polare.contracts import ParameterSource as Src

UNKNOWN = "unknown"
AGE_BANDS = [(0, 50, "<50"), (50, 60, "50-59"), (60, 70, "60-69"), (70, 200, "70+")]
COMPRESSION_BANDS = [(0, 45, "<45 mm"), (45, 65, "45-65 mm"), (65, 999, ">65 mm")]
DENSE, NON_DENSE = "dense (C/D)", "non-dense (A/B)"

CORE_PARAMETERS: list[Parameter] = [
    Parameter(key="density", label="Breast density", source=Src.REPORT, builtin=True,
              description="BI-RADS density category (A-D) from the report.",
              rationale="Dense tissue masks lesions and produces more benign look-alikes."),
    Parameter(key="density_group", label="Dense breasts", source=Src.REPORT, builtin=True,
              description="Density C or D against A or B."),
    Parameter(key="age_band", label="Age", source=Src.EXAM, builtin=True,
              description="Age at the exam, in ten-year bands."),
    Parameter(key="has_prior", label="Prior available", source=Src.REPORT, builtin=True,
              description="A prior mammogram was available for comparison.",
              rationale="Models and readers both lose a reference point on baseline exams."),
    Parameter(key="implants", label="Implants", source=Src.REPORT, builtin=True,
              description="Breast implants noted in the report.",
              rationale="Many models were trained with few implant exams."),
    Parameter(key="post_surgical", label="Post-surgical change", source=Src.REPORT, builtin=True,
              description="Scar or other post-surgical change noted in the report.",
              rationale="Scars can look like architectural distortion."),
    Parameter(key="family_history", label="Family history of breast cancer", source=Src.REPORT, builtin=True,
              description="Family history stated in the report."),
    Parameter(key="personal_history", label="Personal history of breast cancer", source=Src.REPORT, builtin=True,
              description="Prior breast cancer stated in the report."),
    Parameter(key="scanner", label="Scanner", source=Src.EXAM, builtin=True,
              description="Acquisition system (anonymized).",
              rationale="Image appearance differs between systems; models can shift with it."),
    Parameter(key="compression", label="Compressed thickness", source=Src.EXAM, builtin=True,
              description="Mean compressed breast thickness from the image header, in bands."),
]

# Ready-made definitions offered on the Parameters page. Descriptions are our own short
# paraphrases; CPT is a registered trademark of the American Medical Association.
SUGGESTED_PARAMETERS: list[Parameter] = [
    Parameter(key="hidradenitis_suppurativa", label="Hidradenitis suppurativa", source=Src.ICD10, codes=["L73.2"],
              description="ICD-10-CM L73.2 on or before the exam.",
              rationale="Inflammatory nodules and scarring in the axilla and inframammary fold can be "
                        "marked as masses or asymmetries."),
    Parameter(key="ovarian_cancer_history", label="History of ovarian cancer", source=Src.ICD10, codes=["Z85.43"],
              description="ICD-10-CM Z85.43 (personal history of ovarian cancer) on or before the exam.",
              rationale="Linked to hereditary breast and ovarian cancer, so the chance that a mark is "
                        "real is higher before the exam is even read."),
    Parameter(key="prior_breast_biopsy", label="Prior breast biopsy", source=Src.CPT,
              codes=["19081", "19082", "19083", "19084", "19085", "19086", "19100", "19101"],
              description="Percutaneous or open breast biopsy procedure code on or before the exam.",
              rationale="Biopsy markers and local scarring can be marked as calcifications or distortion."),
    Parameter(key="reduction_mammoplasty", label="Reduction mammoplasty", source=Src.CPT, codes=["19318"],
              description="Breast reduction procedure code on or before the exam.",
              rationale="Characteristic scarring and fat necrosis can be marked as distortion or calcifications."),
    Parameter(key="genetic_susceptibility", label="Genetic susceptibility to breast cancer", source=Src.ICD10,
              codes=["Z15.01"], description="ICD-10-CM Z15.01 on or before the exam.",
              rationale="Higher pre-test probability; these patients are often younger with denser breasts."),
    Parameter(key="biopsy_marker_reported", label="Biopsy marker in report", source=Src.REPORT,
              phrases=["biopsy marker", "biopsy clip"],
              description="The report mentions a biopsy marker or clip.",
              rationale="A marker is a small dense object that detectors can label as calcification."),
]

# For two-valued parameters only one side is tested (the other is its complement).
FOCUS_VALUE = {"density_group": DENSE, "has_prior": "no", "agreement": "both"}
VALUE_ORDER = {"density": ["A", "B", "C", "D"], "density_group": [NON_DENSE, DENSE],
               "age_band": [b[2] for b in AGE_BANDS], "compression": [b[2] for b in COMPRESSION_BANDS]}

_PHRASES = {
    "density": {"A": "in almost entirely fatty breasts (A)", "B": "in breasts with scattered density (B)",
                "C": "in heterogeneously dense breasts (C)", "D": "in extremely dense breasts (D)"},
    "density_group": {DENSE: "in dense breasts (C/D)", NON_DENSE: "in non-dense breasts (A/B)"},
    "has_prior": {"no": "when no prior is available", "yes": "when a prior is available"},
    "implants": {"yes": "with implants", "no": "without implants"},
    "post_surgical": {"yes": "with post-surgical change", "no": "without post-surgical change"},
    "family_history": {"yes": "with a family history of breast cancer"},
    "personal_history": {"yes": "with a personal history of breast cancer"},
    "score_band": {"low (<40)": "with a low score (<40)", "mid (40-70)": "with a mid score (40-70)",
                   "high (>=70)": "with a high score (70+)"},
    "agreement": {"both": "when the other model flags the same area",
                  "only": "when the other model does not flag the area"},
}
# The same subgroups in as few words as possible, for the one-line messages.
_SHORT = {
    "density": {v: f"at density {v}" for v in "ABCD"},
    "density_group": {DENSE: "in dense breasts", NON_DENSE: "in non-dense breasts"},
    "has_prior": {"no": "with no prior exam", "yes": "with a prior exam"},
    "post_surgical": {"yes": "after surgery", "no": "without prior surgery"},
    "family_history": {"yes": "with a family history"},
    "personal_history": {"yes": "after breast cancer"},
    "age_band": {"<50": "under age 50", "70+": "at age 70 or older"},
}


# ---------------------------------------------------------------- registry

def custom_path(data_dir: Path | str) -> Path:
    return Path(data_dir) / "custom_parameters.json"


def load_custom(data_dir: Path | str) -> list[Parameter]:
    p = custom_path(data_dir)
    if not p.exists():
        return []
    return [Parameter.model_validate(d) for d in json.loads(p.read_text())]


def save_custom(data_dir: Path | str, params: list[Parameter]) -> None:
    custom_path(data_dir).write_text(json.dumps([p.model_dump(mode="json") for p in params], indent=2) + "\n")


def all_parameters(custom: list[Parameter] | None = None) -> list[Parameter]:
    return CORE_PARAMETERS + list(custom or [])


def fingerprint(params: list[Parameter]) -> str:
    """Stable hash of a parameter list, for cache keys."""
    return hashlib.sha1(json.dumps([p.model_dump(mode="json") for p in params], sort_keys=True).encode()).hexdigest()[:12]


def make_key(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def context_phrase(key: str, value: str, params: list[Parameter] | None = None, short: bool = False) -> str:
    """Plain words for 'in this subgroup', used in every message the radiologist reads.
    `short` gives the few-word form for the one-line messages."""
    if short and value in _SHORT.get(key, {}):
        return _SHORT[key][value]
    if value in _PHRASES.get(key, {}):
        return _PHRASES[key][value]
    if key == "age_band":
        return f"at ages {value}" if short else f"in women aged {value}"
    if key == "scanner":
        return f"on {value.replace('_', ' ')}"
    if key == "compression":
        return f"at {value} thickness" if short else f"with compressed thickness {value}"
    lab = next((p.label for p in (params or []) + SUGGESTED_PARAMETERS if p.key == key), key.replace("_", " "))
    return f"with {lab[0].lower() + lab[1:]}" if value == "yes" else f"without {lab[0].lower() + lab[1:]}"


# ---------------------------------------------------------------- values

def band(value: float, bands: list[tuple[float, float, str]]) -> str:
    return next((lab for lo, hi, lab in bands if lo <= value < hi), UNKNOWN)


def _yes_no(series: pd.Series) -> pd.Series:
    """True/False/None -> 'yes'/'no'/'unknown'."""
    return series.map(lambda v: UNKNOWN if v is None or pd.isna(v) else ("yes" if bool(v) else "no")).astype(str)


def core_attributes(frame: pd.DataFrame) -> pd.DataFrame:
    """Core parameter columns from a frame that has exam fields plus structured-report fields."""
    out = pd.DataFrame(index=frame.index)
    dens = frame["density"].fillna(UNKNOWN).astype(str)
    out["density"] = dens
    out["density_group"] = dens.map({"A": NON_DENSE, "B": NON_DENSE, "C": DENSE, "D": DENSE}).fillna(UNKNOWN)
    out["age_band"] = frame["age"].map(lambda a: band(a, AGE_BANDS))
    for key in ["has_prior", "implants", "post_surgical", "family_history", "personal_history"]:
        out[key] = _yes_no(frame[key])
    out["scanner"] = frame["scanner"].astype(str)
    out["compression"] = frame["compression_mm"].map(lambda c: band(c, COMPRESSION_BANDS))
    return out


def _negated(text: str, start: int) -> bool:
    """Is the phrase at `start` negated earlier in the same sentence?"""
    sentence_start = max(text.rfind(".", 0, start), text.rfind("\n", 0, start)) + 1
    return bool(re.search(r"\b(no|not|without|denies|negative for)\b", text[sentence_start:start], re.I))


def phrase_hit(text: str, phrases: list[str]) -> bool:
    for ph in phrases:
        for m in re.finditer(re.escape(ph), text, re.I):
            if not _negated(text, m.start()):
                return True
    return False


def custom_attribute(param: Parameter, exams: pd.DataFrame, codes: pd.DataFrame, reports: pd.DataFrame) -> pd.Series:
    """'yes' / 'no' for one custom parameter on every exam, using only what was on record by then.

    exams needs exam_id, patient_id, exam_date. Reports passed in must already be limited to
    the ones that exist as of the analysis date.
    """
    if param.source in (Src.ICD10, Src.CPT):
        sel = codes[(codes["system"] == param.source.value)
                    & codes["code"].str.startswith(tuple(param.codes or ["\x00"]))]
        first = sel.groupby("patient_id")["recorded"].min()
    elif param.source == Src.REPORT:
        hit = reports[reports["text"].map(lambda t: phrase_hit(t, param.phrases))]
        first = hit.merge(exams[["exam_id", "patient_id", "exam_date"]], on="exam_id") \
                   .groupby("patient_id")["exam_date"].min()
    else:
        raise ValueError(f"custom parameters need an icd10, cpt or report source, not {param.source}")
    since = exams["patient_id"].map(first)
    return pd.Series((since.notna() & (since <= exams["exam_date"])).map({True: "yes", False: "no"}).to_numpy(),
                     index=exams.index, name=param.key)
