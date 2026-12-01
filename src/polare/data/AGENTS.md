# data/ — owner: @rogyizac (Rohan)

The data layer: what a site already has, and the data model. Also owns `../contracts.py` and `../pipeline.py`.

- `simulator.py`: 6,000 synthetic patients screened about annually from 2023-01 to 2026-12, cancer-enriched.
  Writes exams, the AI inference log, free-text reports, free-text pathology, ICD-10 / CPT history, and
  `sim_truth.jsonl` (answer key). `BEHAVIORS` holds each placeholder model's built-in strengths and weaknesses.
  Benign look-alikes make both models and the radiologist flag the same benign finding sometimes.
- `loaders.py`: `load_world()` → `World` of flat DataFrames. Every other layer reads data only through this.
- `models.py`: `MODELS` registry (`ModelSpec`): kind, localization, finding types, versions, literature class.
- `parameters.py`: core parameters, suggested parameters, custom parameters (`data/custom_parameters.json`),
  and the functions that fill them. A custom parameter may only use codes or reports dated on or before the exam.
- `geometry.py`: the single definition of where breast tissue is (canonical frame). The simulator and the
  image renderer both use it, which is why marks always land inside tissue. `reported_xy` turns a pathology
  location (quadrant, distance from the nipple) into an approximate place on a view.
- `images.py`: procedural mammogram drawings and the `ImageProvider` seam for real images.

When editing
- Keep it deterministic for a given `--seed`; the README demo path depends on the default seed.
- Report and pathology templates and the rule-based extraction in `agent/curation.py` move together: if you add a
  phrase here, check `tests/test_curation.py::test_curation_recovers_the_answer_key_from_text_alone` still passes.
- The pipeline must never read `sim_truth.jsonl`. It is for tests, synthetic images and the demo reveal toggle.
- A new model or version = the `add-model` skill.
- A real-data adapter must emit the same contract objects. Real data never enters git.
- After changing generation logic: `make data && make test && make pipeline`, then check the built-in stories
  still show up in the profiles (Model A: calcification marks in dense breasts, scars, a-1.2 change; Model B:
  calcifications missed, implants, scanner_3).
