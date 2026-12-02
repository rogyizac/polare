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
- `vindr.py`: the optional local VinDr-Mammo sample. `load_sample()` reads the annotation tables and the saved
  reports; `VindrImages` is an `ImageProvider` that decodes the DICOM files (window applied, MONOCHROME1
  inverted), mirrors the chest wall to the left, crops a right and left pair to one size and moves the
  dataset's boxes with the image (`ViewTransform`). `check()` validates the sample and prints counts only.
  A study has no outcome and no mark by construction; the text the app shows for that lives here too.
- `vindr_marks.py`: simulated AI output for a sample exam, as `AIOutput` objects: what the two placeholder models
  could have left, following the habits `BEHAVIORS` gives them in the simulator. Deterministic per exam alias,
  inside breast tissue, never stored. `../overlay.py` then builds the usual `ExamBrief` for that exam from the
  synthetic cohort's history, through a read-only view of the evaluator: the outside exam never enters a count.
  Keep the word "simulated" on everything that comes out of it, and never simulate an outcome for a real exam.
- `vindr_reports.py`: the deterministic report generator for that sample. One report per exam, written only
  from the annotations, every one starting with `REPORT_LABEL`.
- `standin.py`: one dataset. `pair()` gives each sample exam the unread synthetic record that fits what its
  readers recorded (same density; a boxed finding only gets a record whose outcome is a cancer of that type on
  that side; a "no cancer" record never gets a boxed finding; guided stories first). `Placement` moves a mark
  or the outcome marker from the drawing onto the real view: onto the readers' box when it sits on the record's
  cancer, otherwise to the same relative place, always inside the skin line. `summary()` prints counts only.
  `StandIns.lend()` gives each past-case example of one gallery a single real view (the readers' box for the
  first cancer of a type, a view with no box otherwise, no picture twice while another is free); a lent view
  is cleared outside the breast (`clean`) because it may serve an example of the other side.
  The sample exam contributes pixels and a place, never a number.

When editing
- Keep it deterministic for a given `--seed`; the README demo path depends on the default seed.
- Report and pathology templates and the rule-based extraction in `agent/curation.py` move together: if you add a
  phrase here, check `tests/test_curation.py::test_curation_recovers_the_answer_key_from_text_alone` still passes.
- The pipeline must never read `sim_truth.jsonl`. It is for tests, synthetic images and the demo reveal toggle.
- A new model or version = the `add-model` skill.
- A real-data adapter must emit the same contract objects. Real data never enters git.
- VinDr-Mammo is under a restricted license. Work on it through `make vindr-check` (counts only). Do not open,
  print or log a row, an identifier, an image or a report, and keep `repr` of anything that holds them empty.
  Change the report wording only in `vindr_reports.py`, never add a fact the annotations do not hold, then
  regenerate (`make vindr-reports`) and update `tests/test_vindr.py`.
- After changing generation logic: `make data && make test && make pipeline`, then check the built-in stories
  still show up in the profiles (Model A: calcification marks in dense breasts, scars, a-1.2 change; Model B:
  calcifications missed, implants, scanner_3).
