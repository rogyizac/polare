---
name: sync
description: Use when the user wants to pull the latest main into their branch and confirm everything still works.
---
1. `git status` — if there are uncommitted changes, commit them on my current branch first (ask me for a message if unclear).
2. `git pull origin main` (merge, not rebase). Resolve conflicts: keep both sides' intent; for files outside my module prefer main's version and tell me.
3. `make data && make test`.
4. Summarize what changed on main since my last sync (git log, one line per commit) and whether anything affects my module.
