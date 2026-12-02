.PHONY: setup data schemas kb pipeline test lint app demo-check skills vindr-reports vindr-check app-vindr phantom app-phantom

# Local VinDr-Mammo sample (restricted license). It stays on this machine and is never in git.
VINDR_ROOT ?= real_data/vindr-mammo
ifeq ($(origin VINDR_ROOT),command line)
SAMPLE = POLARE_VINDR_ROOT="$(abspath $(VINDR_ROOT))"
endif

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

app:              ## launch the UI on this machine only. With VINDR_ROOT=... the reading list shows that sample's images
	$(SAMPLE) streamlit run app/streamlit_app.py --server.address localhost

demo-check: data schemas kb test   ## must pass before merging to main
	@echo "demo-check OK"

vindr-reports:    ## write one synthetic report per exam of the local VinDr-Mammo sample
	python -m polare.data.vindr_reports "$(VINDR_ROOT)"

vindr-check: vindr-reports   ## regenerate the reports, then validate the sample (prints counts only)
	python -m polare.data.vindr check "$(VINDR_ROOT)"

app-vindr: vindr-check       ## the sample on its own: its images, reader boxes and derived reports, no outcome
	POLARE_VINDR_ROOT="$(abspath $(VINDR_ROOT))" POLARE_DATA_SOURCE=vindr streamlit run app/streamlit_app.py --server.address localhost

PHANTOM ?= data/phantom-sample

phantom:          ## write an invented sample (drawn shapes, nothing from any dataset) for looking at the paired pages
	python -c "import pathlib, shutil, sys; sys.path.insert(0, 'tests'); import test_vindr as t; root = pathlib.Path('$(PHANTOM)'); shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True); t.build_sample(root, t.PHANTOM); print('wrote an invented sample to', root)"

app-phantom: phantom   ## the one-dataset app on that invented sample, port 8502: safe to look at and to screenshot
	POLARE_VINDR_ROOT="$(abspath $(PHANTOM))" streamlit run app/streamlit_app.py --server.address localhost --server.port 8502

skills:           ## Windows fallback: copy shared skills for Claude Code if the symlink didn't survive checkout
	rm -rf .claude/skills && mkdir -p .claude/skills && cp -r .agents/skills/* .claude/skills/
