# Polare
*Your guiding star for breast imaging AI.*

**RSNA 2026 Vibe Coding Hackathon.** Polare is an AI agent that helps breast radiologists get better assistance from the commercial AI tools they already use for screening mammography. For each AI mark, it tells the radiologist how far to trust the mark, based on that vendor's track record against 12-month cancer outcomes. It looks at the same score range, the same breast density, the same finding type, and how many other vendors agree. It also warns when the absence of a mark is not reassuring.

> Synthetic data · anonymized vendors · decision support only

## Quick start
```bash
make setup      # install dependencies and create .env
make data       # generate the synthetic world (~26k exams, 3 vendors)
make test
make app        # http://localhost:8501
```
For LLM-written explanations, set `LLM_PROVIDER` (`anthropic` or `openai`) plus that provider's API key and model in `.env`. Without a key, the app runs in rules-only mode, which works offline.

## How it works
- **Ledger** (`src/polare/ledger`) measures each vendor's mark precision and sensitivity, by context, with confidence intervals. It only uses exams whose 12-month follow-up has closed.
- **Trust rules** (`src/polare/agent/trust.py`) assign each mark a high, moderate or low trust level. These rules are deterministic and auditable.
- **LLM agent** (`src/polare/agent/agent.py`, Claude or OpenAI) uses tools to query the ledger and writes short explanations for the radiologist. It never changes a trust level.
- **UI** (`app/`) has three tabs:
  - **Reading room:** the worklist, a mark map, trust cards, and blind-spot warnings.
  - **Vendor track record:** trends over time, with model-version markers.
  - **Simulated ground truth:** the vendor behaviors the simulator built in.

The simulated vendors have built-in behaviors that the system should rediscover from the data alone:
- **vendor_a** misses calcifications in dense breasts.
- **vendor_b** is noisy until its b-2.1 update.
- **vendor_c** is weak when no prior is available or implants are present. Its c-3.1 update made mass detection worse.

## 90-second demo path (seed 7, as-of 2026-06-01)
1. **Headline numbers.** About 88% of this month's AI marks are low-trust. Turn on "Reveal outcome": only 2 of the 31 marks that landed on a cancer are low-trust.
2. **E006727.** Six AI marks, all low-trust, and there is no cancer. These are marks the radiologist can glance past.
3. **E008204.** A dense-breast cancer with high-trust marks from several vendors, plus a blind-spot warning about vendor_a and calcifications.
4. **E020671.** The radiologist read this exam as BI-RADS 1, and it became an interval cancer. Four high-trust marks agree on the spot. The agent would have said "don't dismiss this."
5. **Vendor track record tab.** False-positive marks per exam drop sharply at vendor_b's b-2.1 update. Vendor_c's sensitivity drops after c-3.1.

## Team setup (private repo)
Works with **Claude Code** and **Codex** (and other agents that read AGENTS.md):
- `AGENTS.md` (root and each module) holds the team rules and module ownership. `CLAUDE.md` imports it, so there's one source of truth.
- Shared workflows are Agent Skills in `.agents/skills/` (`demo-check`, `sync`, `contract-change`, `add-vendor`). Codex reads them there; `.claude/skills` is a symlink to the same folder for Claude Code.
- On Windows, if the symlink doesn't survive checkout, run `make skills` to copy them instead.
