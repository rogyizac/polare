# Architecture

Polare has three layers. Each one only talks to the layer below it, through the objects in `src/polare/contracts.py`.

```
UI LAYER      app/                    reads a Pipeline, asks the agent for exam briefs
                 |
AGENT LAYER   src/polare/agent/       curate -> analyze -> assist
                 |
DATA LAYER    src/polare/data/        raw sources + the parameter registry
```

`src/polare/pipeline.py` wires them: `build()` returns a `Pipeline` (world, ledger, evaluator, profiles, knowledge base).

## Data layer

**Raw sources** are what a site has without Polare. Nothing here is interpreted.

| File | Contract | Content |
|---|---|---|
| `exams.jsonl` | `Exam` | acquisition record: date, age, scanner, compressed thickness |
| `ai_outputs.jsonl` | `AIOutput` | inference log: model, version, exam score, marked regions |
| `reports.jsonl` | `Report` | free-text screening report |
| `pathology.jsonl` | `PathologyReport` | free-text pathology report |
| `codes.jsonl` | `CodeEvent` | ICD-10 and CPT history per patient |

Clinical context (density, history, implants) is deliberately not on `Exam`: it lives in report text and has to be extracted, as it would in practice.

**Models** are registered in `data/models.py` as `ModelSpec`: kind, how it localizes, whether it names a finding type, its version history, and which class of published evidence applies to it.

**Parameters** (`data/parameters.py`) are the dimensions the analysis can stratify on. Core parameters read a field. A custom parameter is defined by ICD-10 codes, CPT codes or report phrases, is filled for every exam using only what was on record by the exam date, and immediately becomes a row in every model's subgroup table. Custom parameters are local state in `data/custom_parameters.json`.

**Geometry** (`data/geometry.py`) is one definition of where breast tissue is, in a canonical frame (x from the chest wall, y from the top of the view). The simulator uses it so marks always land inside tissue; the image renderer uses it so the picture matches.

## Agent layer

### Curate (`agent/curation.py`)

`curate(world, as_of)` returns a `Ledger`:

1. Each report becomes a `StructuredReport`: density, prior available, family and personal history, implants, post-surgical change, BI-RADS as written, and the findings that prompted recall with side, quadrant and depth. Rules do this in bulk so the app works offline; `extract_report_llm` runs the same extraction through the configured LLM.
2. Each pathology report is read (malignant or not, side, quadrant, distance from the nipple, lesion type from the clinical information) and linked to the screening exam it follows, within 12 months. That gives the `Outcome`.
3. Every registered parameter is filled.
4. Every stored mark gets a score band, an agreement label (did the other model flag the same area on the same view) and, once the outcome is in, a hit label. A mark is a hit when it is on the right breast, on the half of the breast that view can show (CC: outer or inner; MLO: upper or lower), and at the right depth. Location in reports is coarse, so matching is deliberately not pixel-exact.

An exam is `unread` for the last 14 days, `matured` after 365 days, and `awaiting_outcome` in between. Nothing dated after `as_of` is read, and only matured exams count toward any number.

An unread exam has no report yet, so its density and history are carried forward from the patient's last report, and the UI says so.

### Analyze (`agent/evaluation.py`, `agent/profile.py`)

Three measures, each with n and a confidence interval:

- **Share of marks on a cancer** (mark precision), by the finding type the model named.
- **Share of cancers marked** (sensitivity), by the true lesion type from the report and pathology.
- **False marks per exam**, the reading burden.

`Evaluator.scan(model)` compares every subgroup with everything else: each value of each parameter, plus score band and agreement. Proportions use a two-proportion z-test, rates a Poisson rate-ratio test. False discoveries are controlled with Benjamini-Hochberg within each family of questions (one measure, one finding type). A subgroup is called a strength or weakness only if q < 0.01 and the effect is at least a 1.5 times rate ratio or a 10-point sensitivity gap. Subgroups that are too small are reported as insufficient, not as no difference.

`build_profile` turns the scan into plain statements, removes ones that repeat each other (nested subgroups, a finding-type row that restates the general row), adds version changes and attaches published priors. Each statement has a `line` (one sentence, no statistics) and `why` rows with the counts.

**Version changes.** Marks per exam is known the day an exam is run, so a new version's change in behavior shows up immediately. Accuracy for that version only arrives a year later. Polare pools versions for accuracy unless marks per exam shows the current version changed for that finding type; then it uses the current version alone.

### Assist (`agent/assist.py`)

For one mark, the comparison group is narrowed one step at a time, and a step is taken only while at least 25 past marks remain:

```
model -> score band -> finding type (if named) -> did the other model flag the same area
      -> exam context the scan found to matter (at most two steps)
```

`p` is the share of that group that was on a cancer, pulled toward the previous step's value so a small group cannot swing it. `trust_score = p / (p + baseline)`, where the baseline is the share of all past AI marks that were on a cancer: 0.5 means as reliable as the average AI mark. At or above 0.75 the mark is "worth a close look", below 0.35 it is "low yield".

**What the radiologist reads** (`agent/wording.py`). Every mark and every exam note has two parts. The `line` is one sentence of at most nine words with no statistics, giving the single fact behind the level, most specific first: both models agree, then an exam context the scan flagged ("Many false hot spots with implants."), then the score. The `why` rows hold the counts ("6 of 972 were on a cancer, about 1 in 160"), what "like this" means, what the other model did, and where the record comes from. They open on request. Words such as "rarely" come from one fixed scale, so the same rate always reads the same way.

The same step produces:

- **What the other model's silence is worth**, from that model's own sensitivity for the lesion type.
- **What the AI may miss here**: one line for a context where a model that ran on this exam misses more. The finding types a silent model tends to miss are shown only when another model's mark makes them matter: that model named the type, or its mark carries no type.
- **A nudge**, only when the AI overlay is off and a mark scores at least 0.85.

**Similar cases** (`agent/similar.py`). Every line also carries a `group`: the ledger filters behind its counts. `similar_cases` returns the past exams in that group in two piles. For a line about marks ("Many false hot spots with implants."), a case failed when the mark was not on a cancer and held up when it was. For a line about misses ("Often misses calcifications."), a case failed when the cancer got no mark and held up when it was marked. The counts are also given for each breast density, and the view can be narrowed to one density. Examples are the most recent matured exams, and the cancer area drawn on a thumbnail comes from the pathology location, which is approximate by design. The "Why" rows of a mark also give the count at that exam's own density.

The LLM (`agent/agent.py`) may reword the summary and write the sentence shown under "Why". It cannot change a trust level, a score, the evidence, a line or a why row, and with no API key the rules text is shown as is.

### Knowledge (`agent/knowledge.py`)

`knowledge/evidence.json` holds verified publications. Some carry `priors`: a published strength or weakness for a class of model, mapped onto a parameter. A new model starts with the priors for its class. The profile then labels each one against local results: confirmed, contradicted, not seen so far, or not yet testable (too little data, or the subgroup is not in the data model yet). `search_pubmed` fetches candidate papers for a person to review; nothing is added automatically.

## One dataset: real images for synthetic records

The synthetic cohort has the record the concept needs but drawn pictures; the local VinDr-Mammo sample has real mammograms but no outcome and no model output. `data/standin.py` joins them on one machine. `pair()` gives each sample exam one unread synthetic record: the same density when such a record exists, a record whose 12-month outcome is a cancer of the same type and side when the readers boxed a finding, a record with no cancer when they boxed nothing, and the guided stories first. A sample exam that no record fits stays out, so the reading list is at most as long as the sample.

The record's marks live in the drawing's geometry. `Placement` moves a point onto the real view: a point on the record's cancer goes onto the readers' box of that type, and any other point keeps its relative height in the breast and its depth between the chest wall and the skin. A mark is shrunk, or stepped toward the middle, until it fits inside the skin line. The answer key's marker for the demo reveal moves the same way.

Past cases in the similar-cases gallery are synthetic exams too, and far more numerous than the sample. `StandIns.lend` gives each example of one gallery a single real view: the first cancer of a type gets a view with a readers' box of that type, every other example a view with no box, and no picture is used twice while another is free. A view may serve an example of the other side, so it is first cleared of everything outside the breast.

The pairing is a display choice made by the demo helper, which may look at the answer key. It changes no number: the ledger, the profiles, the trust levels and the similar cases are computed from the synthetic cohort exactly as without the sample, and the paired sample exam contributes pixels and a place only. The image carries a label saying it is a stand-in, and the app shows it only to a browser on the same machine.

## Working with a model that gives no finding type

An exam-level classifier with a Grad-CAM map gives a score and a coarse region, nothing else. Polare can still use:

- **The exam score and the hot spot's own score band.**
- **Agreement with a model that does name a type.** If both flag the same area, the hot spot borrows that model's type, and in the data agreement is the strongest single signal.
- **True lesion type, after the fact.** The report and pathology give the lesion type of every cancer, so sensitivity by lesion type can be measured for any model even though it never predicts one. This is how the ledger learns that a classifier misses calcifications. It says nothing about one of that model's hot spots, so it is used for one thing only: what the model's silence is worth when the type is known from elsewhere (another model named it, or the radiologist sees it). In the profile it sits apart from strengths and weaknesses (`found_by_type`); in the reading room it appears only when another model's mark puts that type in play.
- **Exam context**: density, age, implants, post-surgical change, prior available, scanner, compressed thickness, and any parameter added from codes or report phrases.

Not built yet, and worth adding once a real model is connected:

- Location of the hot spot: a hot spot on the pectoral muscle, the skin line or an implant edge is a recognizable failure pattern.
- Shape of the saliency map: peak value, area, number of separate hot spots, how concentrated it is.
- Consistency: does the hot spot appear on both views at a compatible depth, and is the score asymmetric between the two breasts.
- Change from the patient's previous exam score.
- Stability under test-time augmentation, and an out-of-distribution score for the image.
- Patient attributes available in EMBED but not simulated here, such as race and ethnicity. Published subgroup differences exist for them (see the knowledge base), so they belong in the data model once real data is connected.

## Connecting real data and real models

Nothing downstream changes if an adapter emits the same contract objects.

- **A real model**: add a `ModelSpec` to `data/models.py` and write its outputs as `AIOutput` rows, with mark coordinates converted to the canonical frame.
- **EMBED**: write an adapter that emits `Exam`, `AIOutput` and either report and pathology text, or `StructuredReport` and `Outcome` directly. EMBED already provides structured descriptors, pathology outcomes and lesion regions of interest, so the text-extraction step can be skipped for those fields. Check field names against the EMBED data dictionary rather than this document.
- **Images**: implement `ImageProvider.view()` in `data/images.py` to return a grayscale array in the canonical frame.
- **VinDr-Mammo sample (built)**: `data/vindr.py` is an `ImageProvider` over a small local sample of VinDr-Mammo v1.0.0. It decodes each DICOM file (stored window applied, MONOCHROME1 inverted), mirrors the image so the chest wall is on the left, crops the right and left view of a projection to one size so they keep one scale, and moves the dataset's reference boxes through the same `ViewTransform`. `data/vindr_reports.py` writes one synthetic report per exam from the annotations alone. The dataset has no pathology, no later exam and no model output, so these studies never become ledger rows: the Reading room and Data curation pages show follow-up, pathology and model performance as unavailable, and a recorded BI-RADS category is never read as an outcome. `make vindr-check` validates a sample and prints counts only. To show the assist on a real image, `data/vindr_marks.py` simulates what the two placeholder models could have marked, and `overlay.py` builds the usual exam brief for that exam through a read-only view of the evaluator: lookups about "this exam" see the outside exam with its recorded density, every count comes from the synthetic cohort, and the outside exam never enters the ledger, a scan or a profile. The marks, the cards and the similar-cases dialog all say that the marks are simulated and the history synthetic.
- **Rules for real data**: keep it under `real_data/` (gitignored). Never commit it, paste it into an issue or pull request, or send it to an external LLM unless the data use agreement allows that. Rules mode needs no network.

## What to call this

The ledger is not reinforcement learning: no policy is trained and nothing is optimized by reward. It is continuous post-deployment performance monitoring with outcome linkage, used at the point of care. "Outcome-linked reliability ledger" describes the data; "context-specific trust calibration" describes what the radiologist receives.

## Limits to state plainly

- The cohort is synthetic and cancer-enriched (about 2% of screens), so absolute numbers are not clinical estimates.
- Report and pathology text comes from templates, which makes rule-based extraction easier than it will be on real text.
- With two models and one site, subgroup findings are associations, not causes: a parameter can stand in for something correlated with it.
- "Confirmed" and "contradicted" for published findings are computed on synthetic data here and only demonstrate the mechanism.
