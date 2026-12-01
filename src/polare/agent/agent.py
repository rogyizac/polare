"""Polare agent: turns the rules-based brief into a radiologist-facing
explanation, pulling extra evidence from the ledger with tools when useful.

Contract: input = ExamBrief from trust.brief_for_exam; output = ExamBrief with
rewritten `summary` and per-card `rationale`. Trust levels and scores are never
changed by the LLM. If no API key or any error -> return the rules brief unchanged.

Works with Claude or OpenAI models: set LLM_PROVIDER in .env (see llm.py).
"""

from __future__ import annotations

import json
from typing import Any, Optional

from polare.agent import llm
from polare.contracts import ExamBrief
from polare.ledger.metrics import Ledger

SYSTEM = """You are Polare, an assistant that helps breast radiologists get better value from the commercial AI tools
they use when reading screening mammograms.
Several commercial AI tools have marked this exam. A rules engine has already assigned each mark a trust
level from that vendor's historical performance against 12-month cancer outcomes. Your job is to explain,
briefly and concretely, which marks deserve attention and which deserve skepticism, and where an absent
mark is not reassuring (blind spots).

Rules:
- Decision support only. Never state a diagnosis or a BI-RADS assessment. The radiologist decides.
- Do not change trust levels. Explain them.
- Every quantitative claim must come from the brief or a tool result. Quote n; call out small samples (n<30).
- Use correct BI-RADS terminology (mass, calcifications, asymmetry, architectural distortion; density A-D).
- Be terse: one or two sentences per mark, a three-sentence-max summary. Radiologists are busy.
- Finish by calling submit_brief exactly once."""

FILTERS = {"type": "object", "description": "Optional column filters, e.g. {\"dense\": true}"}

# Neutral tool definitions (converted per provider in llm.py)
TOOLS = [
    {
        "name": "get_mark_precision",
        "description": "Historical fraction of a vendor's AI marks that landed on a cancer, optionally filtered. "
                       "Filters: score_band ('low (<40)','mid (40-70)','high (>=70)'), vendor_concordance (1-3), "
                       "dense (bool), has_prior (bool), implants (bool), finding_type (vendor label).",
        "parameters": {"type": "object", "properties": {"vendor": {"type": "string"}, "filters": FILTERS},
                       "required": ["vendor"]},
    },
    {
        "name": "get_sensitivity",
        "description": "Historical fraction of cancers a vendor marked, optionally filtered by finding_type "
                       "(true lesion type), dense, has_prior, implants.",
        "parameters": {"type": "object", "properties": {"vendor": {"type": "string"}, "filters": FILTERS},
                       "required": ["vendor"]},
    },
    {
        "name": "get_vendor_trend",
        "description": "Quarterly sensitivity, mark precision, false-positive marks per exam and model version for a "
                       "vendor (last 6 quarters). Use to mention recent model updates.",
        "parameters": {"type": "object", "properties": {"vendor": {"type": "string"}}, "required": ["vendor"]},
    },
    {
        "name": "submit_brief",
        "description": "Submit the final radiologist-facing text.",
        "parameters": {"type": "object", "properties": {
            "summary": {"type": "string"},
            "rationales": {"type": "array", "items": {"type": "object", "properties": {
                "vendor": {"type": "string"}, "mark_id": {"type": "string"}, "rationale": {"type": "string"}},
                "required": ["vendor", "mark_id", "rationale"]}}},
            "required": ["summary", "rationales"]},
    },
]


def run_tool(ledger: Ledger, name: str, args: dict) -> Any:
    f = args.get("filters") or {}
    if name == "get_mark_precision":
        return ledger.mark_precision(args["vendor"], **f).model_dump()
    if name == "get_sensitivity":
        return ledger.sensitivity(args["vendor"], **f).model_dump()
    if name == "get_vendor_trend":
        ts = ledger.time_series(args["vendor"]).tail(6)
        ts["quarter"] = ts["quarter"].astype(str)
        return ts.round(3).to_dict("records")
    raise ValueError(f"unknown tool {name}")


def narrate(ledger: Ledger, brief: ExamBrief, exam: dict, client=None,
            provider: Optional[str] = None, model: Optional[str] = None) -> ExamBrief:
    provider = provider or llm.provider_name()
    model = model or llm.model_name(provider)
    client = client or llm.make_client(provider)
    if client is None:
        return brief

    payload = {"exam": {k: (str(v) if k == "exam_date" else v) for k, v in exam.items()},
               "brief": json.loads(brief.model_dump_json())}
    user = "Explain this exam's AI marks for the radiologist.\n" + json.dumps(payload, default=str)
    try:
        out = llm.run_tool_loop(provider, client, model, SYSTEM, user, TOOLS,
                                lambda n, a: run_tool(ledger, n, a), final_tool="submit_brief")
    except Exception as e:  # network, auth, rate limit: never break the demo
        print(f"[agent] falling back to rules brief: {e}")
        return brief
    return _apply(brief, out, f"{provider}:{model}") if out else brief


def _apply(brief: ExamBrief, out: dict, model: str) -> ExamBrief:
    by_key = {(r["vendor"], r["mark_id"]): r["rationale"] for r in out.get("rationales", [])}
    cards = [c.model_copy(update={"rationale": by_key.get((c.vendor, c.mark_id), c.rationale),
                                  "generated_by": model if (c.vendor, c.mark_id) in by_key else c.generated_by})
             for c in brief.cards]
    return brief.model_copy(update={"summary": out.get("summary", brief.summary), "cards": cards,
                                    "generated_by": model})


def assist(ledger: Ledger, exam_id: str, use_llm: bool = True, client=None,
           provider: Optional[str] = None) -> ExamBrief:
    """Main entry point for the UI."""
    from polare.agent.trust import brief_for_exam
    brief = brief_for_exam(ledger, exam_id)
    if not use_llm or not brief.cards:
        return brief
    exam = ledger.world.exams[ledger.world.exams.exam_id == exam_id].iloc[0].to_dict()
    return narrate(ledger, brief, exam, client=client, provider=provider)
