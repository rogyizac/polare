# Polare — team rules for AI coding agents

This file is the single source of truth for every coding agent on the team (Claude Code, Codex,
Cursor, etc.). `CLAUDE.md` just imports it. Edit this file, not CLAUDE.md.

RSNA 2026 Vibe Coding Hackathon project. Polare tells a breast radiologist how far to rely on each AI
mark on a screening mammogram. It logs what every AI model marked, links it to what happened in the next
12 months, learns in which contexts each model is reliable, and shows that history next to the mark.
Goal: fewer low-value marks to think about (alert fatigue), fewer correct reads changed because the AI
said otherwise (automation bias), and a warning where an absent mark is not reassuring (blind spots).

## First session on a fresh clone
Do this before anything else, then read the `AGENTS.md` in the module you are about to touch.
1. The Makefile calls `python` and `pip` directly, and the project needs Python 3.10+. macOS ships
   only `python3` (3.9), so create and activate a virtualenv first:
   `python3.12 -m venv .venv && source .venv/bin/activate` (any 3.10+ interpreter works; `.venv/` is gitignored).
2. `make setup`, then `make demo-check`. Expect `102 passed` and `demo-check OK`. `data/` is generated
   locally and gitignored, so a fresh clone has no data until this runs.
3. No API key is needed. Without one the app runs in rules-only mode, which is the demo default.
   Never read or print `.env`.
4. Create your branch (see Git workflow) before the first edit.
5. Real images are optional and local. The app works without them (drawings, the full worklist). If the
   person you work with has a local VinDr-Mammo sample, `make app VINDR_ROOT=...` puts its images on the
   reading list (README, "One dataset with real images"). You never look at those pages: no screenshot,
   no page read, no printed row. To see how the paired pages look, run `make app-phantom`, which serves
   the same pages on an invented sample of drawn shapes.

`README.md` has the product description and the demo path (seed 7, today = 2026-12-01). Its numbers
depend on the simulator seed and defaults: if you change the simulator or the thresholds, re-run
`make pipeline`, re-check the demo path and update the README in the same PR.
`docs/architecture.md` explains each layer and how to connect real data and real models.

## Current status and open work (update this section when it changes)
Hackathon ends **December 2, 2026**. Protect the demo: prefer small, safe changes over new features.
- Done (December 1): three-layer redesign. Data layer with free-text reports, pathology and codes;
  agent layer that curates, analyzes and assists; five-page dark UI; knowledge base of 52 verified
  publications; 62 tests.
- Done (December 1): every message is one plain line with the counts behind "Why" (`agent/wording.py`).
  Model B names no finding type, so what it finds and misses by type is kept apart from its strengths
  and weaknesses (`ModelProfile.found_by_type`) and is used only to say what its silence is worth.
- Done (December 1): "See similar cases" under every line opens the past exams behind it, where the
  model failed and where it did not, with counts by breast density (`agent/similar.py`, `app/cases.py`).
- Done (December 2): opt-in local VinDr-Mammo sample mode (`data/vindr.py`, `data/vindr_reports.py`,
  `app/views/vindr_sample.py`). Real four-view images with the dataset's reference boxes and one synthetic
  report per exam, in the Reading room and Data curation pages. Follow-up, pathology and model performance
  are shown as unavailable there. The synthetic cohort stays the default and the shareable build.
- Done (December 2): simulated AI marks on the VinDr-Mammo images (`data/vindr_marks.py`) and the Polare
  check on them (`overlay.py`), under their own toggles. The marks are labeled simulated everywhere, every
  line and count comes from the synthetic cohort's history, and the marks never enter the ledger.
- Done (December 2): one dataset (`data/standin.py`). When the local sample is on this machine, the reading
  list is one exam per sample exam: its real four views, shown with the unread synthetic record that fits
  what its readers recorded (density; a boxed finding gets a record whose outcome is a cancer of that type
  on that side). Marks and the outcome marker are moved onto the real breast. Past cases in the
  similar-cases gallery borrow one real view each, with no picture twice in a gallery. The data-source switch is
  gone; the sample's own pages open only with `POLARE_DATA_SOURCE=vindr` (`make app-vindr`). Without the
  sample, or with `POLARE_IMAGES=synthetic`, the app shows the drawings and the full worklist as before.
- Models are placeholders (`model_a` commercial detector, `model_b` open-source classifier with
  Grad-CAM). No real model output is connected.
- Data is synthetic. EMBED is the planned source for images and outcomes; no adapter exists yet.
- Not written yet: `docs/hackathon.md` (judging criteria and submission rules). The team does not
  have the official text; do not invent it. Write the doc only from text a teammate pastes.
- LLM wording and LLM report extraction are wired and tested with fake clients only. Nobody has run
  them against a live key yet. `agent/llm.py` asks for `max_tokens=2000`, which may be too low for
  models that always think: check before the demo if the LLM is going to be shown.
- Optional idea, not started: SIIM DICOMweb integration. The keys expire December 2, 6 PM CT, so it
  must sit behind a switch with a local fallback. The demo must never depend on it.

## Non-negotiables
- **Only synthetic data in git.** No PHI, no real EMBED rows, no DICOMs, no real MRNs in this repo, in
  issues, in pull requests or in screenshots. Real data lives under `real_data/` (gitignored).
- **Real data stays out of prompts** to an external LLM unless the data use agreement allows it.
  Rules mode needs no network.
- **Placeholder models** (`model_a`, `model_b`). Never attach simulated performance to a real product
  name. Real product names may appear only inside knowledge-base citations of published results.
- **Decision support only.** Nothing in the UI or agent output states a diagnosis or a BI-RADS
  assessment. Recording the BI-RADS a radiologist wrote is fine; producing one is not.
- **Truth = 12-month outcome from pathology**, not the radiologist read.
- **No peeking.** Nothing dated after `as_of` is read; only matured exams count toward any metric.
  The pipeline never reads `sim_truth.jsonl` (tests, synthetic images and the demo reveal only).
- **The LLM explains; rules decide.** Trust levels come from `agent/assist.py`. The app must work with no API key.
- **No citation from memory.** A knowledge-base entry is added only after retrieving the record from
  PubMed or the publisher. Summarize in your own words.
- **Synthetic images are labeled** as synthetic in the viewer, and simulated marks stay inside breast tissue.
- **The VinDr-Mammo sample stays on one machine.** Restricted license: no row, identifier, image, report
  text or derivative in git, in a log, in a screenshot, in a prompt or in any external service. Rules mode
  only. The app shows its images only to a browser on this machine (`standin.local`), and `make app`
  answers this machine only. Test against invented fixtures (`tests/test_vindr.py`,
  `tests/test_standin.py`); on the real sample run `make vindr-check`, which prints counts only. Never
  open or print a case, and never look at a page that shows one: check the look on an invented sample.
  Never turn a recorded BI-RADS category or a reference box into an outcome, a sensitivity or a
  predictive value.
- **A real image may stand in for a synthetic record, and only with the label that says so on the image**
  (`data/standin.py`). The record, its marks and its outcome are synthetic and belong to no person in the
  sample. The sample's annotations are used to pair and to place, nothing else: a paired exam adds nothing
  to the ledger, a profile or a count. In the sample's own pages (`POLARE_DATA_SOURCE=vindr`) no outcome is
  shown at all.
- **Simulated marks on real images are labeled simulated** on the image, in the legend and on every card,
  stay inside the breast, and stay apart from the dataset's reference boxes (circles against dotted
  squares, model colors against violet). A simulated mark on a reader's box is not a hit and is never
  counted.

## Architecture
Three layers. Each talks only to the one below it, through `src/polare/contracts.py`.
```
DATA LAYER    src/polare/data/
  simulator.py -> data/*.jsonl -> loaders.py (World: exams, inference log, reports, pathology, codes)
  models.py (ModelSpec registry)   parameters.py (parameter registry)   geometry.py   images.py
  vindr.py + vindr_reports.py      optional local VinDr-Mammo sample: images, reference boxes, synthetic reports
  vindr_marks.py                   simulated AI marks for that sample (demonstration only, never stored)
  standin.py                       one dataset: which sample exam stands in for which record, and where marks go
        |
AGENT LAYER   src/polare/agent/
  curation.py    report text -> StructuredReport; pathology -> Outcome; marks labeled   => Ledger
  evaluation.py  subgroup scan of each model against outcomes (FDR-controlled)          => SubgroupResult
  profile.py     strengths, weaknesses, version changes, published priors               => ModelProfile
  wording.py     one plain line + the counts behind it ("Why"), shared word scales
  similar.py     the past cases behind a line: failed and held up, by breast density       => SimilarCases
  knowledge.py   knowledge/evidence.json (verified literature + priors), PubMed search
  assist.py      per mark: how reliable have similar marks been here                    => TrustCard, ExamBrief
  agent.py + llm.py   optional LLM rewording (Claude or OpenAI); falls back to rules
        |
UI LAYER      app/
  streamlit_app.py, state.py, theme.py, viewer.py, charts.py, cases.py, views/*.py
```
`src/polare/pipeline.py` wires the chain (`build()` -> `Pipeline`). `src/polare/overlay.py` reads an exam
that is not in the ledger (a VinDr-Mammo exam with simulated marks) against the ledger's history without
adding it to anything. JSON Schemas in `contracts/` are
generated from `contracts.py` with `make schemas`; `docs/knowledge-base.md` is generated from
`knowledge/evidence.json` with `make kb`. Never edit either by hand.

## Module ownership (edit only your own files unless asked)
| Files | Owner | Has its own AGENTS.md |
|---|---|---|
| `src/polare/data/` + `contracts.py` + `pipeline.py` + `overlay.py` | @rogyizac (Rohan) | yes |
| `src/polare/agent/`: `curation.py`, `evaluation.py`, `profile.py`, `knowledge.py` + `knowledge/` | @aawez | yes (shared) |
| `src/polare/agent/`: `assist.py`, `agent.py`, `llm.py` | @theodapamede | yes (shared) |
| `app/` + `.streamlit/` | @f10409 | yes |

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
- `add-model` — add a placeholder model or model version with a story

## Commands
- `make setup` once, then `make data`
- `make test` — run after every change
- `make pipeline` — run curation, evaluation and profiles; prints what each model's profile says
- `make kb` — regenerate `docs/knowledge-base.md` after editing `knowledge/evidence.json`
- `make app` — launch UI at http://localhost:8501
- `make demo-check` — must pass before merging to `main`
- `make app VINDR_ROOT=...` — the same app with that local VinDr-Mammo sample's images on the reading list
  (`POLARE_IMAGES=synthetic` keeps the drawings, for a screenshot or a shared screen)
- `make vindr-check VINDR_ROOT=...` — regenerate the synthetic reports of the local VinDr-Mammo sample and
  validate it (counts only); `make app-vindr VINDR_ROOT=...` opens the sample on its own
- `make app-phantom` — the one-dataset app on an invented sample (`data/phantom-sample`, port 8502): the
  only way an agent looks at the paired pages

## Git workflow
- Branch per person/feature: `rohan/simulator-mimics`, `t3/agent-prompt`. Never commit straight to `main`.
- Small PRs, merge every 2–3 hours. Pull `main` before starting a new task.
- Commit messages: `<module>: <what>` e.g. `agent: add has_prior to blind spots`.
- Mixed tools are fine: one person on Claude Code, another on Codex. Both read this file and the same skills.
- `main` must always run `make demo-check` green — it is the demo.

## LLM inside the app
`LLM_PROVIDER=anthropic|openai` in `.env` picks Claude or an OpenAI model (`src/polare/agent/llm.py`).
Two uses, both optional: rewording the exam brief (`agent.py`) and reading a report (`curation.py`).
Keep new agent features provider-neutral: define tools once in the neutral
`{name, description, parameters}` shape and go through `llm.run_tool_loop`. Test with fake clients for
both providers so CI never needs a key.

## Code style
- Python 3.10+, type hints, pydantic models at module boundaries, pandas inside modules.
- Keep functions small and readable; judges may look at the code.
- UI: dark reading-room surface. Every color lives in `app/theme.py` as a hardcoded hex value; never
  put a color anywhere else. Color carries meaning only: blue and orange identify the two models, gold
  is Polare's star, status colors mark states. Text uses the text tokens, never a data color.
- No taglines or marketing copy in the UI. Plain labels, sentence case.
- Messages to the radiologist: one friendly line of at most 9 words with no statistics
  ("Many false hot spots with implants."). The actual counts ("4 of 113") go in the `why` rows behind
  it. Never state a diagnosis.
- A model that names no finding type (Model B) is never explained with one: use score, agreement with
  the other model and exam context.
- Correct BI-RADS terms: mass, calcifications, asymmetry, architectural distortion; density A–D; screening BI-RADS 0/1/2.
