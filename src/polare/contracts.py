"""Shared data contracts. THE source of truth for every module.

Changing anything here is a contract change: open a PR titled
"contract: ..." and tell the team before merging (see /contract-change).
JSON Schemas in /contracts are generated from these models with `make schemas`.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

CONTRACT_VERSION = "0.1.0"


# ---------- enums ----------

class Laterality(str, Enum):
    L = "L"
    R = "R"


class View(str, Enum):
    CC = "CC"
    MLO = "MLO"


class Density(str, Enum):
    """BI-RADS breast density category."""
    A = "A"  # almost entirely fatty
    B = "B"  # scattered fibroglandular
    C = "C"  # heterogeneously dense
    D = "D"  # extremely dense


class FindingType(str, Enum):
    """BI-RADS mammography finding categories. Many vendors do not label
    marks by type, so AI marks may use UNKNOWN."""
    MASS = "mass"
    CALCIFICATION = "calcification"
    ASYMMETRY = "asymmetry"
    ARCHITECTURAL_DISTORTION = "architectural_distortion"
    UNKNOWN = "unknown"


class ScreeningAssessment(int, Enum):
    """Screening BI-RADS: 0 = recall (incomplete), 1 = negative, 2 = benign."""
    BIRADS_0 = 0
    BIRADS_1 = 1
    BIRADS_2 = 2


class DetectionMode(str, Enum):
    SCREEN_DETECTED = "screen_detected"  # found via recall from this screen
    INTERVAL = "interval"                # diagnosed within 12 mo after a negative screen


class TrustLevel(str, Enum):
    HIGH = "high"          # history supports relying on this mark
    MODERATE = "moderate"  # usual scrutiny
    LOW = "low"            # history says be skeptical in this context


# ---------- exam context ----------

class Exam(BaseModel):
    exam_id: str
    patient_id: str  # synthetic only — never a real MRN
    exam_date: date
    age: int = Field(ge=18, le=110)
    density: Density
    has_prior: bool = Field(description="Prior mammogram available for comparison")
    implants: bool = False


# ---------- AI vendor output (normalized) ----------

class AIMark(BaseModel):
    mark_id: str
    laterality: Laterality
    view: View
    x: float = Field(ge=0, le=1, description="Normalized horizontal position on the view")
    y: float = Field(ge=0, le=1, description="Normalized vertical position on the view")
    score: float = Field(ge=0, le=100, description="Vendor region score rescaled to 0-100")
    finding_type: FindingType = FindingType.UNKNOWN


class AIOutput(BaseModel):
    exam_id: str
    vendor: str = Field(description="Anonymized vendor id, e.g. vendor_a")
    model_version: str
    exam_score: float = Field(ge=0, le=100, description="Exam-level suspicion rescaled to 0-100")
    exam_flag: bool = Field(description="Exam flagged at the vendor's operating point")
    marks: list[AIMark] = Field(default_factory=list)


# ---------- radiologist read ----------

class RadiologistFinding(BaseModel):
    laterality: Laterality
    finding_type: FindingType
    x: Optional[float] = Field(default=None, ge=0, le=1)
    y: Optional[float] = Field(default=None, ge=0, le=1)


class RadiologistRead(BaseModel):
    exam_id: str
    reader_id: str
    assessment: ScreeningAssessment
    findings: list[RadiologistFinding] = Field(default_factory=list)

    @property
    def recalled(self) -> bool:
        return self.assessment == ScreeningAssessment.BIRADS_0


# ---------- outcome (ground truth) ----------

class Outcome(BaseModel):
    """Truth = cancer status within 12 months of the screen (registry/pathology),
    NOT the radiologist's read."""
    exam_id: str
    cancer_within_12mo: bool
    detection_mode: Optional[DetectionMode] = None
    laterality: Optional[Laterality] = None
    finding_type: Optional[FindingType] = None
    lesion_x: Optional[float] = Field(default=None, ge=0, le=1)
    lesion_y: Optional[float] = Field(default=None, ge=0, le=1)
    days_to_diagnosis: Optional[int] = None


# ---------- agent output ----------

class Evidence(BaseModel):
    metric: str           # e.g. "mark_precision", "exam_sensitivity"
    context: str          # e.g. "vendor_a | calcification | density C/D"
    value: float
    ci_low: float
    ci_high: float
    n: int


class TrustCard(BaseModel):
    exam_id: str
    vendor: str
    mark_id: str
    trust_level: TrustLevel
    trust_score: float = Field(ge=0, le=1)
    vendor_concordance: int = Field(ge=1, description="How many vendors marked the same region")
    radiologist_concordance: Optional[bool] = None
    evidence: list[Evidence] = Field(default_factory=list)
    rationale: str
    generated_by: str = Field(description="'rules' or the LLM model id")


class BlindSpot(BaseModel):
    """A context where a vendor historically misses a lesion type: no mark is NOT reassuring."""
    vendor: str
    finding_type: FindingType
    context: str
    sensitivity: float
    baseline: float
    n: int


class ExamBrief(BaseModel):
    """What the radiologist sees for one exam."""
    exam_id: str
    as_of: date
    summary: str
    cards: list[TrustCard] = Field(default_factory=list)
    blind_spots: list[BlindSpot] = Field(default_factory=list)
    generated_by: str


ALL_MODELS = {
    "exam": Exam,
    "ai_output": AIOutput,
    "radiologist_read": RadiologistRead,
    "outcome": Outcome,
    "trust_card": TrustCard,
    "exam_brief": ExamBrief,
}
