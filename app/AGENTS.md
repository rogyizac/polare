# app/ — owner: @f10409

The UI layer. Streamlit, `make app` → http://localhost:8501

- `streamlit_app.py`: entry point, top navigation, shared settings (today's date, LLM wording).
- `state.py`: cached `Pipeline`, exam briefs, image data URIs, the worklist, guided cases.
- `theme.py`: every color, the CSS, small HTML helpers (chips, cards, stat tiles), chart chrome.
- `viewer.py`: the four-view display (R CC | L CC | R MLO | L MLO, back to back) with marks and Polare's stars.
- `charts.py`: subgroup dot-and-interval chart, trends, model against model.
- `cases.py`: the "See similar cases" link and its dialog: past exams behind a line in two piles (failed, held
  up), a tile per breast density, and a density filter. `cases.button(...)` goes under any card whose object has
  a `group`.
- `views/`: `reading_room`, `model_profiles`, `data_curation`, `parameters`, `evidence`.
- One dataset: when the local VinDr-Mammo sample is on this machine, `state.worklist()` is the paired reading
  list (`data/standin.py`) and the Reading room shows real images for synthetic records. Get pixels from
  `state.view_uri()`, marks from `state.on_image()` and the reveal marker from `state.cancer_points()`: never
  draw a ledger coordinate on a real view. The image label is `standin.IMAGE_LABEL`, the footer
  `standin.FOOTER`, every card carries the "Simulated" chip, and the LLM toggle is off. The similar-cases
  gallery gets its pictures from `state.thumbs(examples, model_id)` for the whole gallery at once, so the
  examples are spread over the sample's views. Real images go only to a browser on this machine
  (`state.local_client()`).
- `views/vindr_sample.py`: the same Reading room and Data curation pages for the VinDr-Mammo sample on its
  own (only with `POLARE_DATA_SOURCE=vindr`; there is no switch in the app). Real images in the four-view
  layout, the dataset's reference boxes under their own toggle, the labeled synthetic report, and cards that
  say follow-up, pathology and model performance are unavailable. The other pages show a one-line banner.
  "Simulated AI outputs" draws simulated marks and "Polare check" reads them from the synthetic cohort's
  history (`state.vindr_assist()`), with the notice card, the "Simulated" chips and the note in the
  similar-cases dialog saying so.

Reading flow: the exam opens with no AI. "AI outputs" shows the marks. "Polare check" adds a star per mark
(gold = worth a close look, pale = mixed record, gray outline = low yield). Hovering a star shows one plain line;
the mark's card shows the same line with the counts behind "Why". With the AI hidden, a nudge appears only when a
mark scores at least 0.85.

Rules
- Read a `Pipeline` from `state.current()` and ask `state.brief()` for briefs. Never compute a metric in the UI and
  never read raw files.
- Lead with the `line` (`theme.line`, `theme.note`) and put the counts behind `theme.why(rows)`. Do not write
  message text in the UI and do not show a number next to a line: wording comes from the agent layer.
- `st.html` keeps `<details>`, which is how "Why" opens without a rerun.
- Past-case thumbnails come from `state.thumb()` (`viewer.thumbnail`). They carry the "SYNTHETIC IMAGE" label like
  the big viewer. The counts, the piles and the captions come from `agent/similar.py`: do not rebuild them here.
- Dark reading-room surface. Every color is a hardcoded hex value in `theme.py`; do not put a color anywhere else.
  Blue and orange identify the models (run the palette validator if you change them), gold is the star, status
  colors mark states. Text never wears a data color.
- No taglines. Plain labels in sentence case. Keep the footer line (synthetic data, decision support only) on every page
  and the "SYNTHETIC IMAGE" label in the viewer.
- `st.html` strips inline SVG: use text glyphs or CSS for icons.
- Change widget state from another widget only inside an `on_click` / `on_change` callback.
- Charts: one axis per chart, thin marks, hairline solid grid, a legend for two or more series, values on hover and
  in a table view.
- The demo must work offline (rules mode): conference Wi-Fi is unreliable. The PubMed search is the only network call
  and it fails quietly.
- `guided_cases` peeks at the simulator's answer key to pick teaching cases. That is a demo helper: nothing else in
  the app may do it, except the "Reveal 12-month outcome" toggle.
- VinDr-Mammo sample: read it only through `state.vindr_sample()`, `state.vindr_view_uri()` and
  `state.vindr_boxes()`. Show the alias, never a dataset identifier. Reference boxes are dotted squares in
  `theme.REFERENCE`, never circles and never a model color. AI marks, stars, counts and similar cases appear
  only behind the "Simulated AI outputs" toggle, always with the simulated notice, the "Simulated" chip on
  each card and `mark_note` in the hover text. No LLM in this mode and no outcome reveal. The viewer label is
  `vindr.IMAGE_LABEL`, the footer `vindr.FOOTER`. Do not take screenshots of this mode for a pull request or
  a slide.
- After a UI change: `make test` (tests/test_app.py renders every page) and look at the page in a browser.
  For the paired pages that means `make app-phantom` (invented images, port 8502). Do not open, screenshot or
  read a page served from the real sample; check it with counts instead (`standin.summary`).
