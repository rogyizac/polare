"""Load contract JSONL files into validated objects and flat DataFrames.

Other modules should only touch data through `load_world()` / `World`.
If you add a real data source later (e.g. a vendor export), write an adapter
that emits the same contract objects — nothing downstream should change.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from polare.contracts import AIOutput, Exam, Outcome, RadiologistRead

DEFAULT_DIR = Path(__file__).resolve().parents[3] / "data"


def _read(path: Path, model):
    with open(path) as f:
        return [model.model_validate_json(line) for line in f if line.strip()]


@dataclass
class World:
    exams: pd.DataFrame        # one row per exam
    ai_exams: pd.DataFrame     # one row per (exam, vendor)
    marks: pd.DataFrame        # one row per AI mark, with exam context joined
    reads: pd.DataFrame        # one row per exam
    rad_findings: pd.DataFrame # one row per radiologist finding
    outcomes: pd.DataFrame     # one row per exam
    vendors: list[str]

    def exam_bundle(self, exam_id: str) -> dict:
        """Everything about one exam as plain dicts (handy for the agent and UI)."""
        return {
            "exam": self.exams.loc[self.exams.exam_id == exam_id].iloc[0].to_dict(),
            "ai": self.ai_exams.loc[self.ai_exams.exam_id == exam_id].to_dict("records"),
            "marks": self.marks.loc[self.marks.exam_id == exam_id].to_dict("records"),
            "read": self.reads.loc[self.reads.exam_id == exam_id].iloc[0].to_dict(),
            "rad_findings": self.rad_findings.loc[self.rad_findings.exam_id == exam_id].to_dict("records"),
        }


def load_world(data_dir: Path | str = DEFAULT_DIR) -> World:
    d = Path(data_dir)
    exams = _read(d / "exams.jsonl", Exam)
    outputs = _read(d / "ai_outputs.jsonl", AIOutput)
    reads = _read(d / "reads.jsonl", RadiologistRead)
    outcomes = _read(d / "outcomes.jsonl", Outcome)

    ex = pd.DataFrame([e.model_dump(mode="json") for e in exams])
    ex["exam_date"] = pd.to_datetime(ex["exam_date"])
    ex["dense"] = ex["density"].isin(["C", "D"])

    ai = pd.DataFrame([{k: v for k, v in o.model_dump(mode="json").items() if k != "marks"} for o in outputs])

    mk = pd.DataFrame([
        {"exam_id": o.exam_id, "vendor": o.vendor, "model_version": o.model_version, **m.model_dump(mode="json")}
        for o in outputs for m in o.marks
    ])
    mk = mk.merge(ex[["exam_id", "exam_date", "density", "dense", "has_prior", "implants"]], on="exam_id")

    rd = pd.DataFrame([{"exam_id": r.exam_id, "reader_id": r.reader_id,
                        "assessment": int(r.assessment), "recalled": r.recalled} for r in reads])
    rf = pd.DataFrame([{"exam_id": r.exam_id, **f.model_dump(mode="json")} for r in reads for f in r.findings],
                      columns=["exam_id", "laterality", "finding_type", "x", "y"])
    oc = pd.DataFrame([o.model_dump(mode="json") for o in outcomes])

    return World(exams=ex, ai_exams=ai, marks=mk, reads=rd, rad_findings=rf, outcomes=oc,
                 vendors=sorted(ai["vendor"].unique()))
