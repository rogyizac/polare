"""Polare agent: the optional LLM step that rewords the rules-based brief for the radiologist.

Contract: input = ExamBrief from assist.brief_for_exam; output = ExamBrief with a rewritten
`summary` and per-card `message` (the sentence shown under "Why"). Trust levels, scores,
evidence, the one-line `line` and the `why` rows are never changed by the LLM. No API key,
or any error, returns the rules brief unchanged, so the app works offline.

Works with Claude or OpenAI models: set LLM_PROVIDER in .env (see llm.py).
"""

from __future__ import annotations

import json
from typing import Any, Optional

from polare.agent import llm
from polare.agent.assist import brief_for_exam
from polare.agent.evaluation import Evaluator
from polare.contracts import ExamBrief, ModelProfile

SYSTEM = """You are Polare, an assistant that helps breast radiologists judge how far to rely on AI marks
on a screening mammogram. A rules engine has already assigned each mark a trust level from that model's
track record against 12-month cancer outcomes at this site. Each mark already has a fixed `line` (one
short sentence the radiologist sees first) and `why` rows with the counts. Write the `message` for each
mark: a friendly, plain explanation that the radiologist reads only after opening "Why".

Rules:
- Decision support only. Never state a diagnosis or a BI-RADS assessment. The radiologist decides.
- Do not change trust levels and do not contradict the `line`. Explain them.
- Every number must come from the brief or a tool result. Keep the counts ("4 of 2,537").
- Use correct BI-RADS terms (mass, calcifications, asymmetry, architectural distortion; density A-D).
- A hot spot from a model that names no finding type has no finding type: explain it with its score,
  the other model and the exam context only.
- One or two sentences per mark, one short sentence for the summary.
- Finish by calling submit_brief exactly once."""

FILTERS = {"type": "object", "description": "Optional column filters, e.g. {\"density_group\": \"dense (C/D)\"}"}

# Neutral tool definitions (converted per provider in llm.py)
TOOLS = [
    {
        "name": "get_mark_precision",
        "description": "Share of a model's past marks that were on a cancer, optionally filtered. Filters: "
                       "score_band ('low (<40)', 'mid (40-70)', 'high (>=70)'), finding_type (the model's label), "
                       "agreement ('both', 'only'), or any exam parameter such as density_group, implants, has_prior.",
        "parameters": {"type": "object", "properties": {"model_id": {"type": "string"}, "filters": FILTERS},
                       "required": ["model_id"]},
    },
    {
        "name": "get_sensitivity",
        "description": "Share of cancers a model marked, optionally filtered by finding_type (the TRUE lesion "
                       "type from the report and pathology) or any exam parameter.",
        "parameters": {"type": "object", "properties": {"model_id": {"type": "string"}, "filters": FILTERS},
                       "required": ["model_id"]},
    },
    {
        "name": "get_model_profile",
        "description": "A model's established strengths, weaknesses and version changes at this site.",
        "parameters": {"type": "object", "properties": {"model_id": {"type": "string"}}, "required": ["model_id"]},
    },
    {
        "name": "submit_brief",
        "description": "Submit the final radiologist-facing text.",
        "parameters": {"type": "object", "properties": {
            "summary": {"type": "string"},
            "messages": {"type": "array", "items": {"type": "object", "properties": {
                "model_id": {"type": "string"}, "mark_id": {"type": "string"}, "message": {"type": "string"}},
                "required": ["model_id", "mark_id", "message"]}}},
            "required": ["summary", "messages"]},
    },
]


def run_tool(ev: Evaluator, profiles: dict[str, ModelProfile], name: str, args: dict) -> Any:
    f = args.get("filters") or {}
    if name == "get_mark_precision":
        return ev.mark_precision(args["model_id"], **f).model_dump(mode="json")
    if name == "get_sensitivity":
        return ev.sensitivity(args["model_id"], **f).model_dump(mode="json")
    if name == "get_model_profile":
        p = profiles[args["model_id"]]
        return {"version": p.version, "summary": p.summary, "strengths": [s.text for s in p.strengths],
                "weaknesses": [s.text for s in p.weaknesses], "changes": [s.text for s in p.changes],
                "finds_and_misses_by_pathology_type": [s.text for s in p.found_by_type]}
    raise ValueError(f"unknown tool {name}")


def narrate(ev: Evaluator, brief: ExamBrief, profiles: Optional[dict[str, ModelProfile]] = None, client=None,
            provider: Optional[str] = None, model: Optional[str] = None) -> ExamBrief:
    provider = provider or llm.provider_name()
    model = model or llm.model_name(provider)
    client = client or llm.make_client(provider)
    if client is None:
        return brief
    payload = {"context": ev.ledger.context(brief.exam_id).model_dump(), "brief": json.loads(brief.model_dump_json())}
    user = "Reword this exam's brief for the radiologist.\n" + json.dumps(payload, default=str)
    try:
        out = llm.run_tool_loop(provider, client, model, SYSTEM, user, TOOLS,
                                lambda n, a: run_tool(ev, profiles or {}, n, a), final_tool="submit_brief")
    except Exception as e:  # network, auth, rate limit: never break the demo
        print(f"[agent] falling back to rules brief: {e}")
        return brief
    return _apply(brief, out, f"{provider}:{model}") if out else brief


def _apply(brief: ExamBrief, out: dict, model: str) -> ExamBrief:
    by_key = {(r["model_id"], r["mark_id"]): r["message"] for r in out.get("messages", [])}
    cards = [c.model_copy(update={"message": by_key.get((c.model_id, c.mark_id), c.message),
                                  "generated_by": model if (c.model_id, c.mark_id) in by_key else c.generated_by})
             for c in brief.cards]
    return brief.model_copy(update={"summary": out.get("summary", brief.summary), "cards": cards,
                                    "generated_by": model})


def assist(ev: Evaluator, exam_id: str, profiles: Optional[dict[str, ModelProfile]] = None, use_llm: bool = True,
           client=None, provider: Optional[str] = None) -> ExamBrief:
    """Main entry point for the UI: the rules brief, reworded by the LLM when one is configured."""
    brief = brief_for_exam(ev, exam_id, profiles)
    if not use_llm or not brief.cards:
        return brief
    return narrate(ev, brief, profiles, client=client, provider=provider)
