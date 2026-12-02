# Polare

**RSNA 2026 Vibe Coding Hackathon.** Polare is an agentic framework that helps breast radiologists understand, in real time, when an AI model's output on a screening mammogram is more or less reliable.

> The demonstration uses mammograms from the [VinDr-Mammo](https://physionet.org/content/vindr-mammo/1.0.0/) dataset together with synthetically created data: the exam records, reports, AI outputs and outcomes are simulated, and the two AI models are placeholders. Decision support only: Polare never states a diagnosis or a BI-RADS assessment.

## The problem

Breast radiologists face three main challenges when using AI-based cancer detection tools in screening mammography.

1. **Automation bias.** When AI flags a suspicious area, radiologists may give the flag more weight than it deserves.
2. **Radiologist burnout.** Checking a separate AI output and figuring out whether it is useful adds another step to an already busy reading workflow.
3. **Limited guidance on when to rely on AI.** Even when an AI model performs well overall, radiologists have little guidance on where it performs well or struggles across different patient groups and imaging conditions. Overall performance metrics say little about how the model has performed on exams like the one in front of them.

## The solution

Polare has three layers.

- **Data layer.** Builds and updates a corpus of screening mammography exams, bringing together AI results, radiology findings, patient history, image acquisition details and any data parameters a user suggests.
- **Analysis layer.** Uses this corpus to build a performance profile for each AI model, showing where it has performed well and where it has struggled across patient subgroups and imaging conditions.
- **Communication layer.** Uses the model's performance profile to help the radiologist assess how reliable an AI finding is likely to be on the current exam. It explains which patient and imaging factors inform that assessment and how the model has performed on prior exams with those features, with examples.

For example, if the AI flags an area on a screening mammogram from a patient with post-surgical scarring, Polare can tell the radiologist whether that model has historically performed less reliably on exams with similar scarring. The radiologist can use that information to decide how much weight to give the flag.

In the app, that flag gets a star (bright where marks like it have held up, dim where they have not) and one plain line: "Many false architectural distortion marks after surgery." The counts behind the line open under *Why*, and *See similar cases* shows past exams where the model failed next to ones where it did not.

| Challenge | What Polare does about it |
|---|---|
| Automation bias | The exam opens with no AI. Each mark then comes with how marks like it have held up at this site, before the radiologist leans on it. |
| Radiologist burnout | One short line per mark, with the numbers out of the way until asked for. Low-yield marks step back, and a nudge appears only when a mark has a strong record. |
| Limited guidance on when to rely on AI | A performance profile per model across patient subgroups and imaging conditions, the factors that apply to the exam on screen, counts by breast density and example cases. |

## Quick start

The Makefile calls `python` and `pip` directly and the project needs Python 3.10+, so create a virtual environment first.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
make setup      # install dependencies and create .env
make data       # generate the synthetic cohort (about 22,000 exams, 2 models)
make test
make app        # http://localhost:8501
```

The app runs fully offline. For LLM-written wording, set `LLM_PROVIDER` (`anthropic` or `openai`) plus that provider's API key and model in `.env`. The LLM only rewords: trust levels always come from the rules.

## Where each layer lives in the code

```
DATA LAYER            builds and updates the corpus
  src/polare/data/              what a site already has: exams · AI inference log · free-text reports ·
                                pathology · ICD-10 / CPT codes
                                parameter registry: core fields + parameters a user adds from codes or report phrases
                                vindr.py · standin.py: an optional local VinDr-Mammo sample standing in for the drawings
  agent/curation.py             report text -> structured report · pathology -> 12-month outcome · marks labeled

ANALYSIS LAYER        builds each model's performance profile
  agent/evaluation.py           subgroup evaluation of every model against outcomes
  agent/profile.py              strengths, weaknesses and version changes of each model
  agent/knowledge.py            published evidence = starting profile for a model with little local data

COMMUNICATION LAYER   tells the radiologist how far to rely on a finding
  agent/assist.py               per mark: how reliable have similar marks been here (rules decide)
  agent/wording.py              one plain line per message, with the counts behind "Why"
  agent/similar.py              example cases behind a line: where the model failed and where it did not
  agent/agent.py + llm.py       optional LLM rewording (Claude or OpenAI)
  app/                          Reading room · Model profiles · Data curation · Parameters · Evidence
```

The folders group the same work as data (`src/polare/data/`), agent (`src/polare/agent/`) and UI (`app/`), and `AGENTS.md` and `docs/architecture.md` use those folder names. `src/polare/contracts.py` defines every object that crosses a boundary. `src/polare/pipeline.py` runs the whole chain; `make pipeline` prints the result.

## How it works

1. **Log** (data layer). When an exam is run, each model's output is stored: exam score, marked regions, and the finding type if the model names one. Nothing is judged yet.
2. **Curate** (data layer). When the report is signed, the agent structures it: density, history, implants, post-surgical change, findings, BI-RADS as written. Pathology reports are linked to the screening exam they follow. After 12 months the exam has an outcome and every stored mark is labeled as on a cancer or not. Truth is pathology, not the read.
3. **Analyze** (analysis layer). A script compares every subgroup with everything else for three measures: share of marks on a cancer, share of cancers marked, and false marks per exam. A difference is reported only if it survives false-discovery control at 1% and is large enough to matter. The result is a reliability profile per model.
4. **Assist** (communication layer). For a new exam, each mark is compared with past marks like it: same model, score band, finding type, whether the other model flagged the same area, and any exam context the analysis found to matter. Context for an unread exam (density, history) comes from the patient's previous report. The radiologist first sees one line of under 10 words with no statistics, for example "Many false hot spots with implants." The counts open under *Why*, including the count at this exam's breast density. *See similar cases* opens the past exams behind the line in two piles, where the model failed and where it did not, with the counts for each breast density.
5. **Start from the literature** (analysis layer). A model with little local history starts from published evidence. Each published finding is then labeled confirmed, contradicted, not seen, or not yet testable as local outcomes arrive.

Only exams whose 12-month follow-up has closed are ever used. More detail, including what can be used for a model that gives no finding type, is in [docs/architecture.md](docs/architecture.md).

## The two placeholder models

No real product or published model is connected yet.

| | Model A | Model B |
|---|---|---|
| Kind | commercial detection model (placeholder) | open-source exam classifier (placeholder) |
| Localization | marked region | Grad-CAM saliency hot spot |
| Names the finding type | yes: mass, calcification, asymmetry, architectural distortion | no |
| History in the demo | since January 2023; version a-1.2 from June 2025 | since March 2025 |

The simulator gives each model strengths and weaknesses (`BEHAVIORS` in `src/polare/data/simulator.py`). The pipeline never sees them: it has to rediscover them from the inference log, the report text and the pathology text. With the default seed it finds, among others:

- Model A: calcification marks in dense breasts are mostly false alarms; architectural-distortion marks pile up on surgical scars; it misses about half of asymmetries and architectural distortions; version a-1.2 cut calcification marks per exam from 0.29 to 0.17.
- Model B: misses most calcifications; places 2.7 times as many false hot spots with implants and 1.9 times as many on one scanner.
- Either model alone is right 1% to 4% of the time when the other is silent, and about 25% of the time when both flag the same area.

Model B names no finding type, so its hot spots are judged by score, agreement with Model A and exam context only. What it finds and misses by finding type is known afterwards from the report and pathology. That is shown apart from its strengths and weaknesses and is used for one thing: saying what its silence is worth when Model A marks that kind of finding.

## Demo path (default seed, today = 2026-12-01)

This is the path in a fresh clone, where the images are drawings. The same stories on VinDr-Mammo images are in [Demo path on real images](#demo-path-on-real-images).

The worklist has 201 unread exams with 215 AI marks. Polare rates 171 of them low yield, 20 mixed and 24 worth a close look. Use **Guided cases** in the sidebar:

1. **Both models agree on a finding.** The exam opens with no AI. Polare nudges: "Both models flag the same spot here." Click *Show AI outputs*, then hover a star: "Both models flag this spot, with a high score." Open *Why* on the card for the count: 23 of 27 marks like this were on a cancer.
2. **Many marks, all low yield.** Turn on *AI outputs*: four marks. Turn on *Polare check*: all four step back, each with one line, for example "Many false hot spots on scanner 3." *Why* shows 2 of 363 hot spots like this were on a cancer.
3. **A scar that draws marks.** An architectural-distortion mark on post-surgical change: "Many false architectural distortion marks after surgery." *Why*: 0 of 45.
4. **One model marks, the other is silent.** A calcification mark from Model A with a mixed record: "Many false calcification marks in dense breasts." (4 of 113). Model B is silent, and the exam note says what that is worth: "Model B often misses calcifications." (it marked 14 of 34).
5. **Implants and Grad-CAM hot spots.** Three hot spots from Model B on an exam with implants: "Many false hot spots with implants." *Why*: 0 of 71. Click *See similar cases* under the card: the past hot spots like this, with the count for each breast density.
6. **A cancer one model did not mark.** The honest limit: Model B's only hot spot is in a low-yield group: "Mid score, and Model A marked nothing here." (6 of 972). The exam note is the caution that matters: "Model A often misses architectural distortions and asymmetries." *See similar cases* under that note puts cancers Model A missed next to ones it marked, with the area pathology reported, and shows the count by density (0 of 10 at density D, 23 of 30 at density B). Polare narrows attention; it does not replace the read. With the answer key, 17 of the 24 "close look" marks on this worklist sit on a breast with cancer, against 3 of the 171 low-yield marks.
7. **Model profiles.** Strengths and weaknesses as one line each with the counts under *Why*, the version change, published evidence with its local status, and model against model by lesion type.
8. **Parameters.** Start from the suggestion *Hidradenitis suppurativa* (ICD-10 L73.2) and preview: five Model A weaknesses appear that were invisible before.
9. **Data curation.** Follow one exam from report text to structured record to pathology to outcome.

*Reveal 12-month outcome* in the sidebar shows the simulator's answer key for the open exam.

## Data

The demonstration uses the [VinDr-Mammo](https://physionet.org/content/vindr-mammo/1.0.0/) dataset together with synthetically created data.

- **From VinDr-Mammo: the images.** The Reading room shows real four-view mammograms from a small local sample of the dataset, and the similar-cases gallery shows single views from it. What the dataset records for each exam (breast density, age, the findings its readers boxed) is used for two things only: to choose a fitting record for each image and to place the marks on it.
- **Synthetically created: everything else.** `make data` writes a cohort to `data/` (gitignored): 6,000 patients, about 22,000 exams, free-text reports, pathology reports, code history and the output of the two placeholder AI models. The 12-month outcomes come from that synthetic pathology, and cancer prevalence is enriched to about 2% so subgroups are usable. Every count, model profile and example case in the app comes from this history.
- **How the two meet.** A real image stands in for a synthetic record and says so on the image. The record, its AI marks and its outcome are simulated and belong to no person in the dataset. VinDr-Mammo has no pathology, no later exams and no model output, so it never feeds the ledger. Details are in [One dataset with real images](#one-dataset-with-real-images-optional-one-machine-only).
- **What is in this repo.** Only the synthetic side. VinDr-Mammo is under a restricted license, so its files stay on one machine and never enter git. In a fresh clone the app shows procedural drawings in place of the images, labeled as synthetic in the viewer, and everything else works the same. Simulated marks always fall inside breast tissue, on a drawing or on a real image.
- **Planned source for images with outcomes.** The [EMBED dataset](https://pubmed.ncbi.nlm.nih.gov/36721407/). Real data stays under `real_data/` (gitignored) and never enters git. See [docs/architecture.md](docs/architecture.md#connecting-real-data-and-real-models).

## One dataset with real images (optional, one machine only)

With a small local sample of [VinDr-Mammo v1.0.0](https://physionet.org/content/vindr-mammo/1.0.0/) on the machine, the reading list becomes one exam per sample exam: its real four views, shown with the unread synthetic record that fits what the dataset's readers recorded.

```bash
make app VINDR_ROOT=/path/to/vindr-mammo   # one dataset: synthetic records on that sample's images
```

Setting it up:

1. Get your own access to VinDr-Mammo on PhysioNet and download a small sample yourself (the app was built on 12 exams). The files cannot be shared, so nobody can hand you theirs.
2. Lay the folder out as `breast-level_annotations.csv`, `finding_annotations.csv`, `metadata.csv` and `images/<study>/<image>.dicom`, with only the rows of the exams you downloaded in the three tables. Keep it outside git: `real_data/` is ignored.
3. Run `make setup` (it installs `pydicom`), then `make vindr-check VINDR_ROOT=/path/to/vindr-mammo`. It writes the synthetic reports that the sample's own pages use and validates the folder, printing counts only. It expects 12 exams; for another size run `python -m polare.data.vindr check /path/to/vindr-mammo --expect N`.
4. Run `make app VINDR_ROOT=/path/to/vindr-mammo`.

No sample? `make app-phantom` opens the same paired pages on an invented sample of drawn shapes, on port 8502. It is safe to look at and to screenshot, and it is what reviewers and coding agents use to check the look.

- **Pairing.** The record has the recorded density whenever one exists. A sample exam with a boxed finding gets a record whose 12-month outcome is a cancer of that type on that side; a sample exam with no box gets a record with no cancer. Records that tell a guided story come first. A sample exam that no record fits is left out, and no sample image shows implants, so that guided case is not offered.
- **Placement.** The record's marks and the outcome marker were made for a drawing. They are moved onto the real view: onto the readers' box when they sit on the record's cancer, otherwise to the same relative place, always inside the breast.
- **What it claims.** The image is a stand-in and says so ("VINDR-MAMMO IMAGE · SYNTHETIC RECORD"). The report, the AI marks and the outcome are synthetic and belong to no person in the sample; every mark is labeled simulated. The dataset's annotations are used to pair and to place, never as an outcome. Every count still comes from the synthetic history.
- **Past cases.** The similar-cases gallery shows each past exam on one real view that stands in for it: a view with a readers' box of the same type for the first cancer of a type, a view with no box otherwise, and no picture twice in one gallery.
- **Where it runs.** The app answers this machine only and shows real images only to a browser on it. `POLARE_IMAGES=synthetic` keeps the drawings, for a screenshot, a recording or a shared screen. Without the sample the app is unchanged: drawings, the full worklist and the demo path above.

### Demo path on real images

With the 12-exam sample this was built on, the sidebar lists 10 exams with 25 AI marks: Polare rates 15 low yield, 2 mixed and 8 worth a close look. Five guided cases are offered. The lines and counts are the ones in the demo path above, because every count still comes from the synthetic history. Another sample gives another list.

1. **Both models agree on a finding.** The record's cancer is shown on an exam where the dataset's readers boxed a finding of that type. Polare nudges: "Both models flag the same spot here." Click *Show AI outputs*: all three marks sit on the readers' box ("Both models flag this spot, with a high score.", 23 of 27).
2. **Many marks, all low yield.** Four marks on an image with no boxed finding, all stepping back: "Many false hot spots on scanner 3." (2 of 363).
3. **One model marks, the other is silent.** "Many false calcification marks in dense breasts." (4 of 113), with the exam note "Model B often misses calcifications."
4. **A scar that draws marks.** Three low-yield marks, one of them "Many false architectural distortion marks after surgery." (0 of 25). The image shows no scar: it is a stand-in for the record.
5. **A cancer one model did not mark.** The honest limit, on a real finding: Model A made no mark, and Model B's only hot spot sits on the readers' box yet reads "Mid score, and Model A marked nothing here." (6 of 972), low yield. Turn on *Reveal 12-month outcome* to show the record's cancer on that box.

*See similar cases* under any card shows the past exams on stand-in views as well. The implants case is not offered, because no sample image shows implants.

## The VinDr-Mammo sample on its own (optional)

The Reading room and Data curation pages can also show the same small local sample of [VinDr-Mammo v1.0.0](https://physionet.org/content/vindr-mammo/1.0.0/): real four-view mammograms with the reference boxes drawn by the dataset's readers and one synthetic report per exam, written only from those annotations and labeled "Synthetic report derived from VinDr-Mammo annotations".

The dataset is under a restricted data license, so the sample is not in this repo. It stays on one machine, outside git, and is used in rules mode only: no row, identifier, image or report text goes into a prompt, a log, a screenshot or any external service. Exams are shown under an alias ("VinDr 01"). The synthetic cohort stays the default and is the shareable build.

```bash
make vindr-check VINDR_ROOT=/path/to/vindr-mammo   # regenerate the reports, validate the sample: counts only
make app-vindr   VINDR_ROOT=/path/to/vindr-mammo   # open the app on the sample
```

Without `VINDR_ROOT` the folder is `real_data/vindr-mammo` (gitignored). `POLARE_VINDR_ROOT` in `.env` does the same as the make variable, and `POLARE_DATA_SOURCE=vindr` opens this mode. There is no switch inside the app.

VinDr-Mammo has no pathology, no later exams and no model output. In this mode follow-up, pathology and model performance are shown as unavailable, and a recorded BI-RADS category or a reference box is never read as an outcome, sensitivity or predictive value. Model profiles, similar past cases and the 12-month ledger keep coming from the synthetic cohort.

To tell the story on a real image, turn on *Simulated AI outputs* and then *Polare check*. The marks are simulated: no model was run on these images. They follow the habits of the two placeholder models (Model B stays silent on calcifications, Model A leaves extra calcification marks in dense breasts) and are labeled "Simulated" on the image, in the legend and on every card. Polare then reads them exactly as it reads a worklist exam, using the exam's recorded density, and every line, count and similar case comes from the synthetic cohort's history. Nothing about the exam on screen is counted, and the simulated marks never enter the ledger.

## Supporting literature

[docs/knowledge-base.md](docs/knowledge-base.md) lists 52 publications retrieved from PubMed or the publisher, with what each one found and why it matters here, plus the questions the literature does not settle. It is generated from `knowledge/evidence.json` (`make kb`), which also supplies the published starting profiles.

## Team setup

Works with Claude Code and Codex (and other agents that read AGENTS.md):

- `AGENTS.md` (root and each module) holds the team rules and module ownership. `CLAUDE.md` imports it.
- Shared workflows are Agent Skills in `.agents/skills/` (`demo-check`, `sync`, `contract-change`, `add-model`). `.claude/skills` is a symlink to the same folder.
- On Windows, if the symlink doesn't survive checkout, run `make skills` to copy them instead.
