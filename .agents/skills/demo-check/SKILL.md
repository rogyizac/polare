---
name: demo-check
description: Use before merging to main or before presenting, to verify the repo is demo-ready (data, schemas, knowledge base, tests, app).
---
1. Run `make demo-check`. If anything fails, find the cause and fix it if it's in my module; otherwise tell me which module/owner.
2. Run `git status` and confirm `contracts/*.schema.json` and `docs/knowledge-base.md` have no uncommitted diff (if they do, `contracts.py` or `knowledge/evidence.json` changed without `make schemas` / `make kb` being committed).
3. The app is covered by tests/test_app.py (every page renders, the reading flow and the nudge work). If those were skipped, `data/` is missing: run `make data`.
4. Run `make pipeline` and check each model still lists strengths, weaknesses and its version change.
5. Report: PASS/FAIL per step, in four lines max.
