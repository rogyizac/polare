.PHONY: setup data schemas kb pipeline test lint app demo-check skills

setup:            ## install everything (run once)
	pip install -e ".[dev]"
	@test -f .env || cp .env.example .env

data:             ## regenerate the small synthetic cohort into data/
	python -m polare.data.simulator --out data --patients 6000 --seed 7

schemas:          ## regenerate contracts/*.schema.json from contracts.py
	python -m polare.export_schemas

kb:               ## regenerate docs/knowledge-base.md from knowledge/evidence.json
	python -m polare.agent.knowledge

pipeline:         ## curate, evaluate and build model profiles; prints a summary, writes data/derived/
	python -m polare.pipeline

test:
	pytest -q

lint:
	ruff check src app tests

app:              ## launch the demo UI
	streamlit run app/streamlit_app.py

demo-check: data schemas kb test   ## must pass before merging to main
	@echo "demo-check OK"

skills:           ## Windows fallback: copy shared skills for Claude Code if the symlink didn't survive checkout
	rm -rf .claude/skills && mkdir -p .claude/skills && cp -r .agents/skills/* .claude/skills/
