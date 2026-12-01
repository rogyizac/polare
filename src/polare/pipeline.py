"""The whole pipeline in one call: raw record -> curated ledger -> evaluation -> profiles.

  data layer    load_world()             exams, inference log, reports, pathology, codes
  agent layer   curate()                 structured reports, 12-month outcomes, parameters
                Evaluator / scan()       subgroup evaluation against outcomes
                build_profiles()         per-model reliability profiles (+ published priors)
  ui layer      app/                     reads a Pipeline, never raw files

Run: python -m polare.pipeline            (prints a summary and writes data/derived/)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from polare.agent.curation import Ledger, curate
from polare.agent.evaluation import Evaluator
from polare.agent.knowledge import load_kb
from polare.agent.profile import build_profiles
from polare.contracts import EvidenceEntry, ModelProfile, Parameter
from polare.data.loaders import DEFAULT_DIR, World, load_world


@dataclass
class Pipeline:
    world: World
    ledger: Ledger
    evaluator: Evaluator
    profiles: dict[str, ModelProfile]
    kb: list[EvidenceEntry]


def build(world: Optional[World] = None, as_of=None, parameters: Optional[list[Parameter]] = None,
          data_dir: Path | str = DEFAULT_DIR, kb: Optional[list[EvidenceEntry]] = None) -> Pipeline:
    world = world or load_world(data_dir)
    kb = load_kb() if kb is None else kb
    ledger = curate(world, as_of=as_of, parameters=parameters)
    evaluator = Evaluator(ledger)
    return Pipeline(world=world, ledger=ledger, evaluator=evaluator, profiles=build_profiles(evaluator, kb), kb=kb)


def export(p: Pipeline, out_dir: Path) -> None:
    """Write the derived artifacts so they can be inspected or handed to another tool."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "profiles.json").write_text(json.dumps(
        {m: prof.model_dump(mode="json") for m, prof in p.profiles.items()}, indent=2) + "\n")
    for m in p.profiles:
        p.evaluator.scan_frame(m).to_csv(out_dir / f"subgroups_{m}.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run curation, subgroup evaluation and profile building.")
    ap.add_argument("--data", default=str(DEFAULT_DIR))
    ap.add_argument("--as-of", default=None, help="Analysis date (default: last exam date)")
    a = ap.parse_args()
    p = build(data_dir=a.data, as_of=a.as_of)
    c = p.ledger.counts()
    print(f"as of {p.ledger.as_of.date()}: {c['exams']} exams, {c['reports']} reports structured, "
          f"{c['matured']} with a 12-month outcome ({c['cancers']} cancers), {c['awaiting']} awaiting, "
          f"{c['unread']} unread; {len(p.kb)} knowledge-base entries")
    for m, prof in p.profiles.items():
        print(f"\n{m} {prof.version}: {prof.summary}")
        for sign, group in [("+", prof.strengths), ("-", prof.weaknesses), ("by type", prof.found_by_type),
                            ("~", prof.changes)]:
            for s in group:
                print(f"  {sign} {s.line}  [{s.text}]")
        for s in prof.priors:
            print(f"  ? [{s.status}] {s.text}")
    export(p, Path(a.data) / "derived")
    print(f"\nwrote {Path(a.data) / 'derived'}/")


if __name__ == "__main__":
    main()
