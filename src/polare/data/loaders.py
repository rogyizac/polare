"""Load the raw sources into validated, flat DataFrames.

Every other layer reads data only through `load_world()` / `World`. To connect a real
source later (an EMBED extract, a vendor export, a RIS feed), write an adapter that
emits the same contract objects: nothing downstream should change. Real data never
enters git: keep it under real_data/ (gitignored) and point `load_world` at it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from polare.contracts import AIOutput, CodeEvent, Exam, ModelSpec, PathologyReport, Report
from polare.data.models import MODELS

DEFAULT_DIR = Path(__file__).resolve().parents[3] / "data"
MARK_COLUMNS = ["exam_id", "model_id", "model_version", "mark_id", "laterality", "view", "x", "y",
                "radius", "score", "finding_type"]


def _read(path: Path, model):
    with open(path) as f:
        return [model.model_validate_json(line) for line in f if line.strip()]


@dataclass
class World:
    """The raw record of a site: nothing here has been interpreted yet."""
    exams: pd.DataFrame      # one row per exam: acquisition record
    ai_exams: pd.DataFrame   # one row per (exam, model): the inference log
    marks: pd.DataFrame      # one row per marked region
    reports: pd.DataFrame    # one row per exam: free-text report
    pathology: pd.DataFrame  # one row per pathology report
    codes: pd.DataFrame      # one row per ICD-10 / CPT code event
    models: list[ModelSpec]
    data_dir: Path

    @property
    def last_exam_date(self) -> pd.Timestamp:
        return self.exams["exam_date"].max()

    def sim_truth(self) -> dict[str, dict]:
        """Simulator answer key by exam id. For tests, synthetic images and the demo reveal only."""
        path = self.data_dir / "sim_truth.jsonl"
        if not path.exists():
            return {}
        with open(path) as f:
            return {d["exam_id"]: d for d in map(json.loads, f)}


def load_world(data_dir: Path | str = DEFAULT_DIR) -> World:
    d = Path(data_dir)
    exams = pd.DataFrame([e.model_dump(mode="json") for e in _read(d / "exams.jsonl", Exam)])
    exams["exam_date"] = pd.to_datetime(exams["exam_date"])

    outputs = _read(d / "ai_outputs.jsonl", AIOutput)
    ai = pd.DataFrame([o.model_dump(mode="json", exclude={"marks"}) for o in outputs])
    marks = pd.DataFrame(
        [{"exam_id": o.exam_id, "model_id": o.model_id, "model_version": o.model_version,
          **m.model_dump(mode="json")} for o in outputs for m in o.marks], columns=MARK_COLUMNS)

    reports = pd.DataFrame([r.model_dump() for r in _read(d / "reports.jsonl", Report)])
    path = pd.DataFrame([p.model_dump(mode="json") for p in _read(d / "pathology.jsonl", PathologyReport)],
                        columns=["accession", "patient_id", "collected", "text"])
    path["collected"] = pd.to_datetime(path["collected"])
    codes = pd.DataFrame([c.model_dump(mode="json") for c in _read(d / "codes.jsonl", CodeEvent)],
                         columns=["patient_id", "system", "code", "recorded"])
    codes["recorded"] = pd.to_datetime(codes["recorded"])

    return World(exams=exams, ai_exams=ai, marks=marks, reports=reports, pathology=path, codes=codes,
                 models=list(MODELS), data_dir=d)
