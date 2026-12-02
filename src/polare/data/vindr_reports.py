"""One synthetic report per VinDr-Mammo study, written only from its published annotations.

This is the deterministic generator behind the local VinDr-Mammo sample (see vindr.py). It reads
the three annotation tables and writes `synthetic_reports.jsonl` next to them. Nothing leaves the
sample folder, nothing is printed except a count, and no language model is involved.

What a report may say: the views acquired, the recorded age when present, the density and BI-RADS
category each breast was given by the dataset's readers, and the finding labels with the views they
were boxed on. What it never says: priors, history, morphology, quadrant, size or pathology, and it
never claims that boxes on two views are the same lesion. Every report starts with REPORT_LABEL.

Run: python -m polare.data.vindr_reports <sample folder>      (or: make vindr-reports)
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

REPORT_LABEL = "Synthetic report derived from VinDr-Mammo annotations"
SOURCE = "VinDr-Mammo v1.0.0"
REPORTS_FILE = "synthetic_reports.jsonl"
SECTIONS = ("Technique", "Breast density", "Findings", "Recorded assessment (VinDr-Mammo)")
SIDES = {"R": "Right", "L": "Left"}
VIEWS = {(side, view) for side in SIDES for view in ("CC", "MLO")}
COORDINATES = ("xmin", "ymin", "xmax", "ymax")
DENSITIES = {
    "A": "almost entirely fatty",
    "B": "scattered areas of fibroglandular density",
    "C": "heterogeneously dense",
    "D": "extremely dense",
}


def grouped_rows(path: Path, key: str) -> dict[str, list[dict]]:
    grouped = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            grouped[row[key]].append(row)
    return grouped


def recorded_values(rows, column: str, pattern: str) -> list[str]:
    values = set()
    for row in rows:
        match = re.fullmatch(pattern, row[column].strip(), flags=re.IGNORECASE)
        if match:
            values.add(match[1].upper())
    return sorted(values)


def finding_labels(row: dict) -> list[str]:
    """The labels on one finding row, without the dataset's "No Finding" placeholder."""
    return [label.strip() for label in ast.literal_eval(row["finding_categories"])
            if label.strip().casefold() != "no finding"]


def has_box(row: dict) -> bool:
    return all(row[field].strip() for field in COORDINATES)


def finding_text(rows) -> str:
    by_label = defaultdict(set)
    for row in rows:
        if has_box(row):
            for label in finding_labels(row):
                by_label[label].add(row["view_position"])
    if not by_label:
        return "No localized finding is annotated in VinDr-Mammo."
    summaries = [f"{label} ({', '.join(sorted(views))})" for label, views in sorted(by_label.items())]
    return "Annotations by view — " + ", ".join(summaries) + "."


def make_report(images, findings, metadata) -> str:
    view_keys = {(row["laterality"], row["view_position"]) for row in images}
    if len(images) != 4 or view_keys != VIEWS:
        raise ValueError("An exam is missing one or more standard views")
    technique = "Bilateral full-field digital mammography with CC and MLO views."
    ages = recorded_values(metadata, "Patient's Age", r"(\d{1,3})\s*Y?")
    if len(ages) == 1 and 0 < int(ages[0]) <= 89:
        technique += f" Recorded age {int(ages[0])} years."

    density_lines = []
    finding_lines = []
    assessment_lines = []
    for side, label in SIDES.items():
        breast = [row for row in images if row["laterality"] == side]
        density = recorded_values(breast, "breast_density", r"(?:DENSITY\s+)?([A-D])")
        density_text = ", ".join(f"{value} ({DENSITIES[value]})" for value in density)
        recorded = recorded_values(breast, "breast_birads", r"(?:BI-RADS\s+)?([1-5])")
        recorded_text = ", ".join(f"BI-RADS {value}" for value in recorded)
        localized = finding_text([row for row in findings if row["laterality"] == side])
        density_lines.append(f"{label} breast. {density_text or 'Density unavailable.'}")
        finding_lines.append(f"{label} breast. {localized}")
        assessment_lines.append(f"{label} breast. {recorded_text or 'Assessment unavailable.'}")

    return "\n\n".join([
        REPORT_LABEL,
        f"Technique\n{technique}",
        "Breast density\n" + "\n".join(density_lines),
        "Findings\n" + "\n".join(finding_lines),
        "Recorded assessment (VinDr-Mammo)\n" + "\n".join(assessment_lines),
    ])


def generate(sample: Path) -> dict[str, str]:
    """Report text by study id, in study-id order. Reads the annotation tables only."""
    images = grouped_rows(sample / "breast-level_annotations.csv", "study_id")
    findings = grouped_rows(sample / "finding_annotations.csv", "study_id")
    metadata = grouped_rows(sample / "metadata.csv", "SOP Instance UID")
    reports = {}
    for study, views in sorted(images.items()):
        metadata_rows = [row for view in views for row in metadata.get(view["image_id"], ())]
        reports[study] = make_report(views, findings.get(study, ()), metadata_rows)
    return reports


def write(sample: Path) -> int:
    """Regenerate the reports file in the sample folder. Returns how many reports were written."""
    os.umask(0o077)
    reports = generate(sample)
    destination = sample / REPORTS_FILE
    temporary = destination.with_suffix(".jsonl.part")
    with temporary.open("w", encoding="utf-8") as file:
        for study, report in reports.items():
            file.write(json.dumps({"study_id": study, "source": SOURCE, "text": report}) + "\n")
    temporary.replace(destination)
    return len(reports)


def read(sample: Path) -> dict[str, list[str]]:
    """Saved report texts by study id (a list, so a duplicate can be detected by the caller)."""
    saved = defaultdict(list)
    path = sample / REPORTS_FILE
    if path.exists():
        with path.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    record = json.loads(line)
                    saved[record["study_id"]].append(record["text"])
    return saved


def is_labeled(text: str) -> bool:
    lines = text.split("\n")
    return lines[0] == REPORT_LABEL and all(section in lines for section in SECTIONS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sample", type=Path, help="Path to the private VinDr-Mammo sample")
    args = parser.parse_args()
    print(f"Wrote {write(args.sample)} labeled synthetic reports locally.")


if __name__ == "__main__":
    main()
