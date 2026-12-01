# agent/ — owner: Teammate 3

- `trust.py`: deterministic trust scoring → `TrustCard` per mark, `ExamBrief` per exam. This decides trust levels.
- `agent.py` + `llm.py`: provider-neutral tool-use loop (Claude or OpenAI via LLM_PROVIDER). Input = rules brief; tools = ledger queries; output via `submit_brief`.
  Rewrites `summary` and `rationale` only. Any error / no key → returns the rules brief.

Rules
- The LLM never changes `trust_level` or `trust_score`.
- Every number in LLM text must come from the brief or a tool result. Keep the system prompt's terminology rules.
- Test with fake clients for both providers (see tests/test_agent.py) so CI never needs an API key.
- Ideas: cache briefs per exam_id; a "why low trust?" follow-up chat; a worklist-level summary
  ("12 of 15 marks today are low-trust; 2 blind-spot warnings").
