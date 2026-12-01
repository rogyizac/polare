---
name: add-model
description: Use when adding a new placeholder AI model, or a new version of one, with a specific strength/weakness story (e.g. "great on architectural distortion, terrible with implants").
---
Add the model the user described. Placeholders only: never attach simulated behavior to a real product name.

- Registry: add a `ModelSpec` to `MODELS` in src/polare/data/models.py (next free id: model_c, ...). Set `kind`, `localization`, `reports_finding_type`, `literature_class` and the version list with effective dates. A new version of an existing model is just another `ModelVersion`.
- Behavior: add a `Behavior` to `BEHAVIORS` in src/polare/data/simulator.py with the story in `stories`. Encode it with `sens`, `sens_mult`, `fp_rate`, `fp_mult`, `site_fp` and, for a version change, `version_overrides`. Keep other values realistic.
- Color: add a hardcoded color to `MODEL_COLORS` in app/theme.py and run the palette validator on the full set against the panel surface (tell the app owner in the PR).
- `make data && make test`, then `make pipeline` and confirm the story shows up in that model's strengths, weaknesses or version changes. If it does not, the effect is too small for the cohort: say so rather than loosening the thresholds.
