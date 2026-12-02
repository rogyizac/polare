"""Shared data contracts. THE source of truth for every layer.

Three groups, one per layer boundary:
- Raw sources (data layer): what a site already has: exams, AI inference log,
  free-text reports, pathology, billing codes.
- Curated ledger (agent layer, curation + analysis): structured reports, 12-month
  outcomes, subgroup results, per-model reliability profiles.
- Reading-time output (agent layer, assist): trust cards and the exam brief the UI shows.

Changing anything here is a contract change: open a PR titled "contract: ..." and tell
the team before merging (see the contract-change skill). JSON Schemas in /contracts are
generated from these models with `make schemas`.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Optional, Union

from pydantic import BaseModel, Field

CONTRACT_VERSION = "0.2.3"


# ---------------------------------------------------------------- enums

class Laterality(str, Enum):
    L = "L"
    R = "R"


class View(str, Enum):
    CC = "CC"
    MLO = "MLO"


class Density(str, Enum):
    """BI-RADS breast density category."""
    A = "A"  # almost entirely fatty
    B = "B"  # scattered fibroglandular density
    C = "C"  # heterogeneously dense
    D = "D"  # extremely dense


class FindingType(str, Enum):
    """BI-RADS mammography finding categories. UNKNOWN = the model gives a region but no type
    (for example a Grad-CAM hot spot from an open-source classifier)."""
    MASS = "mass"
    CALCIFICATION = "calcification"
    ASYMMETRY = "asymmetry"
    ARCHITECTURAL_DISTORTION = "architectural_distortion"
    UNKNOWN = "unknown"


class Quadrant(str, Enum):
    UPPER_OUTER = "upper outer"
    UPPER_INNER = "upper inner"
    LOWER_OUTER = "lower outer"
    LOWER_INNER = "lower inner"


class ScreeningAssessment(int, Enum):
    """Screening BI-RADS as written by the radiologist: 0 = recall, 1 = negative, 2 = benign.
    Polare records this from the report; it never produces one."""
    BIRADS_0 = 0
    BIRADS_1 = 1
    BIRADS_2 = 2


class DetectionMode(str, Enum):
    SCREEN_DETECTED = "screen_detected"  # found through recall from this screen
    INTERVAL = "interval"                # diagnosed within 12 months after a negative screen


class ModelKind(str, Enum):
    COMMERCIAL = "commercial"
    OPEN_SOURCE = "open_source"


class Localization(str, Enum):
    REGION = "region"    # detector output: a marked region, usually with a finding type
    GRADCAM = "gradcam"  # saliency hot spot from an exam-level classifier, no finding type


class ExamStatus(str, Enum):
    UNREAD = "unread"                      # on the worklist, no report yet
    AWAITING_OUTCOME = "awaiting_outcome"  # reported, 12-month follow-up still open
    MATURED = "matured"                    # follow-up closed, outcome known


class ParameterSource(str, Enum):
    EXAM = "exam"      # acquisition record (RIS / DICOM header)
    REPORT = "report"  # radiology report text
    ICD10 = "icd10"    # diagnosis codes on or before the exam
    CPT = "cpt"        # procedure codes on or before the exam


class EvidenceSource(str, Enum):
    LOCAL = "local"                      # this site, this model version
    EARLIER_VERSION = "earlier_version"  # this site, all versions pooled (current version too new)
    LITERATURE = "literature"            # published evidence, not yet testable locally
    NONE = "none"


class TrustLevel(str, Enum):
    HIGH = "high"          # history supports relying on this mark
    MODERATE = "moderate"  # usual scrutiny
    LOW = "low"            # history says marks like this are rarely cancer here


# ---------------------------------------------------------------- data layer: models under watch

class ModelVersion(BaseModel):
    version: str
    effective: date


class ModelSpec(BaseModel):
    """One AI model the site runs. Placeholders until real models are connected."""
    model_id: str = Field(description="Anonymized id, e.g. model_a")
    label: str
    kind: ModelKind
    localization: Localization
    reports_finding_type: bool = Field(description="True if marks carry mass / calcification / ... labels")
    literature_class: str = Field(description="Which published evidence applies before local data exists")
    description: str
    versions: list[ModelVersion]
    placeholder: bool = True


# ---------------------------------------------------------------- data layer: raw sources

class Exam(BaseModel):
    """Acquisition record. Clinical context (density, history) is NOT here: it comes from reports."""
    exam_id: str
    patient_id: str  # synthetic only, never a real MRN
    exam_date: date
    age: int = Field(ge=18, le=110)
    scanner: str = Field(description="Anonymized scanner id, e.g. scanner_1")
    compression_mm: float = Field(ge=10, le=120, description="Mean compressed breast thickness")


class AIMark(BaseModel):
    """One marked region. Coordinates are in the canonical view frame: x = 0 at the chest
    wall and grows toward the nipple; y = 0 at the top (CC: lateral, MLO: superior)."""
    mark_id: str
    laterality: Laterality
    view: View
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    radius: float = Field(default=0.05, gt=0, le=0.5, description="Region size, normalized")
    score: float = Field(ge=0, le=100, description="Region score rescaled to 0-100")
    finding_type: FindingType = FindingType.UNKNOWN


class AIOutput(BaseModel):
    """One model's inference on one exam, as logged at the time of the exam."""
    exam_id: str
    model_id: str
    model_version: str
    exam_score: float = Field(ge=0, le=100, description="Exam-level suspicion rescaled to 0-100")
    exam_flag: bool = Field(description="Exam flagged at the model's operating point")
    localization: Localization
    marks: list[AIMark] = Field(default_factory=list)


class Report(BaseModel):
    """Free-text screening mammography report."""
    exam_id: str
    text: str


class PathologyReport(BaseModel):
    """Free-text pathology report. Linked to a screening exam by the curation step, not here."""
    accession: str
    patient_id: str
    collected: date
    text: str


class CodeEvent(BaseModel):
    """One diagnosis (ICD-10-CM) or procedure (CPT) code on a patient's record."""
    patient_id: str
    system: ParameterSource  # icd10 or cpt
    code: str
    recorded: date


class Parameter(BaseModel):
    """One dimension of the data model that subgroup analysis can stratify on.
    Built-in parameters read a field; custom ones are defined by codes or report phrases."""
    key: str
    label: str
    source: ParameterSource
    description: str = ""
    codes: list[str] = Field(default_factory=list, description="Code prefixes (ICD-10 or CPT sources)")
    phrases: list[str] = Field(default_factory=list, description="Report phrases (report source)")
    builtin: bool = False
    rationale: str = Field(default="", description="Why this might change AI performance")


# ---------------------------------------------------------------- agent layer: curated ledger

class ReportFinding(BaseModel):
    finding_type: FindingType
    laterality: Laterality
    quadrant: Optional[Quadrant] = None
    depth: Optional[str] = None


class StructuredReport(BaseModel):
    """What the curation step extracts from one free-text report."""
    exam_id: str
    density: Optional[Density] = None
    has_prior: Optional[bool] = Field(default=None, description="Prior mammogram available for comparison")
    family_history: Optional[bool] = None
    personal_history: Optional[bool] = None
    implants: Optional[bool] = None
    post_surgical: Optional[bool] = None
    assessment: Optional[ScreeningAssessment] = None
    findings: list[ReportFinding] = Field(default_factory=list)
    extracted_by: str = Field(default="rules", description="'rules' or the LLM model id")


class Outcome(BaseModel):
    """Truth = cancer status within 12 months of the screen (pathology), NOT the radiologist's read."""
    exam_id: str
    cancer_within_12mo: bool
    detection_mode: Optional[DetectionMode] = None
    laterality: Optional[Laterality] = None
    quadrant: Optional[Quadrant] = None
    finding_type: Optional[FindingType] = None
    histology: Optional[str] = None
    days_to_diagnosis: Optional[int] = None


class Evidence(BaseModel):
    metric: str    # "mark_precision", "sensitivity", "fp_per_exam"
    context: str   # human-readable stratum, e.g. "Model A · calcification · dense (C/D)"
    value: float
    ci_low: float
    ci_high: float
    n: int
    source: EvidenceSource = EvidenceSource.LOCAL


class SubgroupResult(BaseModel):
    """One row of the subgroup evaluation: a subgroup against everything else."""
    model_id: str
    metric: str
    finding_type: Optional[str] = None
    parameter: str
    value: str
    k: float
    n: int
    rate: float
    ci_low: float
    ci_high: float
    rest_rate: float
    rest_n: int
    q_value: Optional[float] = Field(default=None, description="Benjamini-Hochberg adjusted p-value")
    verdict: str = Field(description="strength | weakness | neutral | insufficient")


class WhyRow(BaseModel):
    """One row of the deeper view behind a short line: a label and the counts or detail."""
    label: str
    text: str


class ProfileStatement(BaseModel):
    """One line of a model's reliability profile."""
    kind: str = Field(description="strength | weakness | change | prior")
    metric: str
    finding_type: Optional[str] = None
    parameter: Optional[str] = None
    value: Optional[str] = None
    line: str = Field(default="", description="The one plain line shown first: under 10 words, no statistics")
    why: list[WhyRow] = Field(default_factory=list, description="The counts behind the line, shown on request")
    group: Optional[dict[str, Union[str, list[str]]]] = Field(
        default=None, description="Ledger filters for the past cases behind this line (agent/similar.py); "
                                  "None when there are none to show")
    text: str = Field(description="The full sentence with its numbers (exports, LLM tools)")
    rate: Optional[float] = None
    rest_rate: Optional[float] = None
    n: Optional[int] = None
    source: EvidenceSource = EvidenceSource.LOCAL
    status: str = Field(default="established",
                        description="established | confirmed | contradicted | not_observed | untested")
    direction: Optional[str] = Field(default=None, description="Published priors only: lower | higher")
    targets: list[str] = Field(default_factory=list,
                               description="Subgroups this applies to, as 'parameter=value'")
    references: list[str] = Field(default_factory=list, description="Knowledge-base entry ids")


class ModelProfile(BaseModel):
    """The reliability template for one model: what to rely on, what to doubt, what is unknown."""
    model_id: str
    version: str
    as_of: date
    n_exams: int
    n_cancers: int
    overall: list[Evidence] = Field(default_factory=list)
    strengths: list[ProfileStatement] = Field(default_factory=list)
    weaknesses: list[ProfileStatement] = Field(default_factory=list)
    found_by_type: list[ProfileStatement] = Field(
        default_factory=list,
        description="Only for a model that names no finding type: what it finds and misses by the type recorded "
                    "in the report and pathology. It says what the model's silence is worth, never what a mark means.")
    changes: list[ProfileStatement] = Field(default_factory=list)
    priors: list[ProfileStatement] = Field(default_factory=list)
    summary: str = ""
    generated_by: str = "rules"


# ---------------------------------------------------------------- agent layer: reading-time output

class ExamContext(BaseModel):
    """What is known about an exam before it is read, with where each value came from."""
    exam_id: str
    attributes: dict[str, str] = Field(default_factory=dict)
    provenance: dict[str, str] = Field(default_factory=dict)


class TrustCard(BaseModel):
    exam_id: str
    model_id: str
    model_version: str
    mark_id: str
    trust_level: TrustLevel
    trust_score: float = Field(ge=0, le=1, description="0.5 = as reliable as the average AI mark")
    historical_rate: float = Field(ge=0, le=1, description="Share of similar past marks that were cancer")
    agreement: str = Field(description="both | only | single: did the other model flag the same area")
    stratum: str = Field(description="What 'marks like this' means, e.g. 'calcification · mid score · dense'")
    headline: str
    line: str = Field(default="", description="The one plain line shown first: under 10 words, no statistics")
    why: list[WhyRow] = Field(default_factory=list, description="The counts behind the line, shown on request")
    group: Optional[dict[str, Union[str, list[str]]]] = Field(
        default=None, description="Ledger filters for the past cases behind this line (agent/similar.py); "
                                  "None when there are none to show")
    message: str = Field(description="The full sentence with its counts. The LLM may reword this, never the line")
    cautions: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    generated_by: str = Field(default="rules", description="'rules' or the LLM model id")


class BlindSpot(BaseModel):
    """A context where a model misses a lesion type more often: no mark is NOT reassuring."""
    model_id: str
    finding_type: str
    context: str
    sensitivity: float
    baseline: float
    n: int
    line: str = Field(default="", description="The one plain line shown first: under 10 words, no statistics")
    why: list[WhyRow] = Field(default_factory=list, description="The counts behind the line, shown on request")
    group: Optional[dict[str, Union[str, list[str]]]] = Field(
        default=None, description="Ledger filters for the past cases behind this line (agent/similar.py); "
                                  "None when there are none to show")
    text: str = Field(description="The full sentence with its counts")
    source: EvidenceSource = EvidenceSource.LOCAL


class ExamBrief(BaseModel):
    """Everything the reading room shows for one exam."""
    exam_id: str
    as_of: date
    summary: str
    cards: list[TrustCard] = Field(default_factory=list)
    blind_spots: list[BlindSpot] = Field(default_factory=list)
    adjudication: list[str] = Field(default_factory=list, description="Short lines on how the models compare here")
    nudge: Optional[str] = Field(default=None,
                                 description="One line, shown when AI is hidden but a mark is highly reliable")
    generated_by: str = "rules"


class DensityCount(BaseModel):
    """Past cases at one breast density: how many held up, out of how many."""
    density: str
    k: int = Field(description="Held up: marks on a cancer, or cancers the model marked")
    n: int
    plain: str = Field(default="", description="The same count as a natural frequency, e.g. 'about 1 in 160'")


class CaseExample(BaseModel):
    """One past exam shown as an example behind a line: one view, the model's marks on it, the outcome."""
    exam_id: str
    exam_date: date
    age: int
    density: str
    laterality: Laterality
    view: View
    marks: list[AIMark] = Field(default_factory=list, description="This model's marks on that view")
    hits: list[str] = Field(default_factory=list, description="mark_ids that were on the cancer")
    cancer_x: Optional[float] = Field(default=None, description="Approximate cancer site on this view, from the "
                                                                "pathology location; None when this breast had none")
    cancer_y: Optional[float] = None
    cancer_type: Optional[str] = Field(default=None, description="Finding type of the cancer in this breast, if any")
    failed: bool = Field(description="True = the model failed here: a mark off a cancer, or a cancer with no mark")
    caption: str
    outcome: str = Field(description="What happened in the 12 months after this exam (recorded, never predicted)")


class SimilarCases(BaseModel):
    """The past cases behind a line, in two piles, with counts by breast density."""
    model_id: str
    kind: str = Field(description="marks (how often its marks are right) | cancers (how many cancers it marks)")
    density: Optional[str] = Field(default=None, description="Density this view is narrowed to; None = all")
    k: int
    n: int
    plain: str = ""
    summary: str = Field(description="The count in words, e.g. '6 of 972 hot spots were on a cancer, about 1 in 160'")
    by_density: list[DensityCount] = Field(default_factory=list, description="Always for every density")
    failed_label: str
    held_label: str
    n_failed: int
    n_held: int
    failed: list[CaseExample] = Field(default_factory=list, description="Most recent examples where it failed")
    held: list[CaseExample] = Field(default_factory=list, description="Most recent examples where it held up")


# ---------------------------------------------------------------- knowledge base

class LiteraturePrior(BaseModel):
    """A published strength or weakness, usable before local data exists."""
    model_class: str = Field(description="commercial_detection | open_source_classifier | any_ai")
    metric: str = Field(description="sensitivity | false_positive | precision | localization")
    direction: str = Field(description="lower | higher")
    parameter: str
    values: list[str] = Field(default_factory=list)
    finding_type: Optional[str] = None
    statement: str


class EvidenceEntry(BaseModel):
    """One verified publication in the knowledge base."""
    id: str
    topic: str
    title: str
    authors: str
    journal: Optional[str] = None
    year: Optional[int] = None
    pmid: Optional[str] = None
    doi: Optional[str] = None
    url: Optional[str] = None
    source: str = "pubmed"
    study: str = ""
    finding: str
    relevance: str = ""
    priors: list[LiteraturePrior] = Field(default_factory=list)


ALL_MODELS = {
    "model_spec": ModelSpec,
    "exam": Exam,
    "ai_output": AIOutput,
    "report": Report,
    "pathology_report": PathologyReport,
    "code_event": CodeEvent,
    "parameter": Parameter,
    "structured_report": StructuredReport,
    "outcome": Outcome,
    "subgroup_result": SubgroupResult,
    "model_profile": ModelProfile,
    "trust_card": TrustCard,
    "exam_brief": ExamBrief,
    "similar_cases": SimilarCases,
    "evidence_entry": EvidenceEntry,
}
