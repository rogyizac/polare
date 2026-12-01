# Polare — team rules for AI coding agents

This file is the single source of truth for every coding agent on the team (Claude Code, Codex,
Cursor, etc.). `CLAUDE.md` just imports it. Edit this file, not CLAUDE.md.

RSNA 2026 Vibe Coding Hackathon project. Polare is an AI agent that helps breast radiologists get better
assistance from the commercial AI tools they use on screening mammography. It tells the radiologist, per AI mark, how much
to trust it, based on each vendor's historical performance against 12-month cancer outcomes.
Goal: fewer low-value marks to think about (less alert fatigue), and warnings where an absent
mark is not reassuring (blind spots).

## Non-negotiables
- **Synthetic data only.** No PHI, no real EMBED rows, no DICOMs, no real MRNs in this repo or in prompts.
- **Anonymized vendors** (`vendor_a/b/c`). Never attach simulated performance to a real company name.
- **Decision support only.** Nothing in the UI or agent output states a diagnosis or a BI-RADS assessment.
- **Truth = 12-month outcome**, not the radiologist read. Radiologist agreement is a separate signal.
- **No peeking.** Ledger metrics only use exams whose follow-up window has closed as of `as_of`.
- **The LLM explains; rules decide.** Trust levels come from `agent/trust.py`. The app must work with no API key.

## Architecture
```
data/simulator.py  ->  data/*.jsonl  ->  data/loaders.py (World)
                                            |
                                   ledger/metrics.py (Ledger: precision, sensitivity, blind spots, trends)
                                            |
                                   agent/trust.py (rules -> TrustCard, ExamBrief)
                                            |
                                   agent/agent.py + llm.py (Claude or OpenAI tool-use loop rewrites text only; falls back to rules)
                                            |
                                   app/streamlit_app.py (Reading room, Vendor track record)
```
Contracts between modules: `src/polare/contracts.py` (pydantic). JSON Schemas in `contracts/` are
generated from it with `make schemas` — never edit them by hand.

## Module ownership (edit only your own folder unless asked)
| Folder | Owner | Has its own AGENTS.md |
|---|---|---|
| `src/polare/data/` + `contracts.py` | Rohan | yes |
| `src/polare/ledger/` | Teammate 2 | yes |
| `src/polare/agent/` | Teammate 3 | yes |
| `app/` | Teammate 4 | yes |

Need something from another module? Prefer adding a small function in *your* module that calls
theirs. If you truly need to change theirs, keep it minimal and mention it in the PR.

## Contract changes
`contracts.py` is shared. Changing it = use the `contract-change` skill. Additive changes (new optional field)
are fine; renames/removals need a heads-up to the whole team first.

## Shared skills (`.agents/skills/`)
Workflows live as Agent Skills (SKILL.md), readable by both tools. Claude Code: `/demo-check`.
Codex: `$demo-check` or `/skills`. If your tool can't load skills, open the SKILL.md and follow it.
- `demo-check` — verify main is demo-ready
- `sync` — pull main into your branch and re-test
- `contract-change` — safely change `contracts.py`
- `add-vendor` — add a simulated vendor with a story

## Commands
- `make setup` once, then `make data`
- `make test` — run after every change
- `make app` — launch UI at http://localhost:8501
- `make demo-check` — must pass before merging to `main`

## Git workflow
- Branch per person/feature: `rohan/simulator-mimics`, `t3/agent-prompt`. Never commit straight to `main`.
- Small PRs, merge every 2–3 hours. Pull `main` before starting a new task.
- Commit messages: `<module>: <what>` e.g. `ledger: add has_prior to blind spots`.
- Mixed tools are fine: one person on Claude Code, another on Codex. Both read this file and the same skills.
- `main` must always run `make demo-check` green — it is the demo.

## LLM inside the app
`LLM_PROVIDER=anthropic|openai` in `.env` picks Claude or an OpenAI model for the explanation step
(`src/polare/agent/llm.py`). Keep new agent features provider-neutral: define tools once in the neutral
`{name, description, parameters}` shape and go through `llm.run_tool_loop`.

## Code style
- Python 3.10+, type hints, pydantic models at module boundaries, pandas inside modules.
- Keep functions small and readable; judges may look at the code.
- Figures/UI: white background, hardcoded hex colors (no theme variables). Vendor colors live in `app/streamlit_app.py`.
- Correct BI-RADS terms: mass, calcifications, asymmetry, architectural distortion; density A–D; screening BI-RADS 0/1/2.
