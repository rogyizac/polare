---
name: demo-check
description: Use before merging to main or before presenting, to verify the repo is demo-ready (data, schemas, tests, app parses).
---
1. Run `make demo-check`. If anything fails, find the cause and fix it if it's in my module; otherwise tell me which module/owner.
2. Run `git status` and confirm `contracts/*.schema.json` has no uncommitted diff (if it does, contracts.py changed without `make schemas` being committed).
3. Run `python -c "import ast,sys; ast.parse(open('app/streamlit_app.py').read())"` to make sure the app parses.
4. Report: PASS/FAIL per step, in three lines max.
