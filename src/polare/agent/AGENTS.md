# agent/ — owners: @aawez (curate + analyze), @theodapamede (assist + LLM)

The agent layer has three jobs. Rules do all of them; the LLM is optional in two places.

Curate and analyze — @aawez
- `curation.py`: `curate(world, as_of)` → `Ledger`. Structures each report, links pathology to the screening exam it
  follows, fills every parameter, labels each stored mark (score band, agreement, hit). `extract_report_llm` is the
  optional LLM path for one report.
- `evaluation.py`: `Evaluator(ledger)`. `mark_precision`, `sensitivity`, `fp_per_exam` (each returns `Evidence` with
  n and a CI) and `scan(model_id)`, the subgroup comparison with Benjamini-Hochberg control per (measure, finding type).
- `profile.py`: `build_profile` → `ModelProfile`: plain statements, version changes, published priors with a local status.
- `knowledge.py`: loads `knowledge/evidence.json`, renders `docs/knowledge-base.md`, searches PubMed for candidates.

Wording — shared
- `wording.py`: every message has a `line` (one sentence, at most `MAX_WORDS` = 9 words, no statistics) and
  `why` rows (the counts, opened on request). The word scales live here ("rarely", "often misses"), so the same
  rate always reads the same way. `fit()` picks the first candidate that is short enough.

Assist — @theodapamede
- `assist.py`: `score_mark` → `TrustCard`, `brief_for_exam` → `ExamBrief`. This decides trust levels, blind spots,
  what the other model's silence is worth, and the nudge. The line gives one reason, most specific first:
  both models agree, then exam context, then the score. A mark with a finding type cites an exam-context reason
  only if the scan established it for that type.
- `similar.py`: `similar_cases(ev, model_id, kind, group, density)` → `SimilarCases`. The past cases behind a
  line, in two piles (failed, held up), with counts for each breast density. Every `TrustCard`, `BlindSpot` and
  local `ProfileStatement` carries the `group` (ledger filters) to pass in, so the counts here always equal the
  counts the line quotes. `kind` is `marks` or `cancers` (`kind_of(metric)`).
- `agent.py` + `llm.py`: provider-neutral tool-use loop (Claude or OpenAI via LLM_PROVIDER). Input = rules brief;
  tools = evaluator queries and the model profile; output via `submit_brief`. Rewrites `summary` and card `message`
  (the sentence shown under "Why") only, never a `line` or a `why` row.

Rules
- No peeking: use `ledger.marks[matured]`, `model_exams`, `cancers`. Never touch raw files or `sim_truth.jsonl` here.
  Past cases shown as examples follow the same rule, and a cancer's place on the image comes from the pathology
  report (`geometry.reported_xy`), never from the answer key.
- Every metric returns n and an interval. Never show a bare number, and never call a subgroup "no difference"
  when it was too small to test: that is `insufficient`.
- Do not loosen `FDR`, `RATIO`, `GAP` or the minimum sizes to make a story appear. If a real effect is not
  found, the cohort is too small for it: say so.
- The LLM never changes `trust_level`, `trust_score` or evidence. Every number in LLM text must come from the
  brief or a tool result. Any error or no key → the rules brief.
- A `line` has at most 9 words and no statistics; the counts go in `why`. tests/test_wording.py enforces both.
  Nothing states a diagnosis or a BI-RADS assessment.
- Model B names no finding type. Nothing about one of its hot spots may use one. What it finds and misses by
  type comes from the report and pathology: it goes in `ModelProfile.found_by_type`, and in the reading room it
  appears only when the other model's mark makes that type matter (see `_relevant_misses`).
- Test with fake clients for both providers (tests/test_agent.py, tests/test_curation.py) so CI never needs a key.
- A knowledge-base entry needs a record you actually retrieved (PubMed or publisher). Then `make kb`.
- Ideas: calibration plots per model; change-point detection on marks per exam; location-aware Grad-CAM checks
  (pectoral muscle, skin line, implant edge); a "why low yield?" follow-up chat; LLM-proposed codes for a new parameter.
