# ledger/ — owner: Teammate 2

`metrics.py` → `Ledger(world, as_of, followup_days)`: the historical evidence the agent relies on.

- `annotate_marks`: hit (mark within 0.10 of the true lesion, same side), vendor concordance, radiologist concordance, score band.
- `mark_precision(vendor, **filters)` → `Evidence`, shrunk toward the vendor's overall rate (SHRINK_K pseudo-counts).
- `sensitivity(vendor, **filters)` → `Evidence` over cancers.
- `blind_spots(exam)`: contexts where a vendor's sensitivity for a lesion type drops ≥15 points.
- `time_series(vendor)`: quarterly trends + model version (dashboard).

Rules
- Never use outcomes of exams after `as_of - followup_days` for scoring (time_series(use_all=True) is the one
  labeled exception, for the dashboard).
- Every metric returns n and a Wilson CI. Don't return a bare number.
- Ideas if you have time: calibration plots per vendor, change-point detection on trends (alert when a model
  update shifts performance), per-reader agreement, operating-point analysis.
