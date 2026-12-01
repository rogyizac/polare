# Polare — team rules for AI coding agents

This file is the single source of truth for every coding agent on the team (Claude Code, Codex,
Cursor, etc.). `CLAUDE.md` just imports it. Edit this file, not CLAUDE.md.

RSNA 2026 Vibe Coding Hackathon project. Polare is an AI agent that helps breast radiologists get better
assistance from the commercial AI tools they use on screening mammography. It tells the radiologist, per AI mark, how much
to trust it, based on each vendor's historical performance against 12-month cancer outcomes.
Goal: fewer low-value marks to think about (less alert fatigue), and warnings where an absent
mark is not reassuring (blind spots).

## First session on a fresh clone
Do this before anything else, then read the `AGENTS.md` in the module you are about to touch.
1. The Makefile calls `python` and `pip` directly, and the project needs Python 3.10+. macOS ships
   only `python3` (3.9), so create and activate a virtualenv first:
   `python3.12 -m venv .venv && source .venv/bin/activate` (any 3.10+ interpreter works; `.venv/` is gitignored).
2. `make setup`, then `make demo-check`. Expect `13 passed` and `demo-check OK`. `data/` is generated
   locally and gitignored, so a fresh clone has no data until this runs.
3. No API key is needed. Without one the app runs in rules-only mode, which is the demo default.
   Never read or print `.env`.
4. Create your branch (see Git workflow) before the first edit.

`README.md` has the product description and the 90-second demo path (seed 7, as-of 2026-06-01).
Those exam IDs and numbers depend on the simulator seed and defaults: if you change the simulator,
re-check the demo path and update the README in the same PR.

## Current status and open work (update this section when it changes)
Hackathon ends **December 2, 2026**. Protect the demo: prefer small, safe changes over new features.
- Done: simulator, ledger, trust rules, agent with rules fallback, three-tab Streamlit app, 13 tests.
- Not written yet: `docs/hackathon.md` (judging criteria and submission rules). The team does not
  have the official text yet; do not invent it. Write the doc only from text a teammate pastes.
- Optional idea, not started: show real screening mammograms from RSNA's public MIRA datasets in the
  Reading room. This needs an explicit team exception to "Synthetic data only" below, the simulated
  AI marks must stay inside breast tissue, and the UI must label them as simulated.
- Optional idea, not started: SIIM DICOMweb integration. The keys expire December 2, 6 PM CT, so it
  must sit behind a switch with a local fallback. The demo must never depend on it.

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
| `src/polare/data/` + `contracts.py` | @rogyizac (Rohan) | yes |
| `src/polare/ledger/` | @aawez | yes |
| `src/polare/agent/` | @theodapamede | yes |
| `app/` | @f10409 | yes |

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
