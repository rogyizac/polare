---
name: add-vendor
description: Use when adding a new simulated AI vendor with a specific strength/weakness story (e.g. "great on architectural distortion, terrible with implants").
---
Add a new `VendorProfile` to `VENDORS` in src/polare/data/simulator.py with the story the user described.

- Next free id (vendor_d, ...). Write the one-line `story`.
- Encode the story with sens / dense_mult / no_prior_mult / implant_mult / fp_rate / version_overrides, keeping other values realistic.
- Add a hardcoded color for it in app/streamlit_app.py VENDOR_COLORS (tell the app owner in the PR).
- `make data && make test`, then check with the Ledger that the story is detectable (print the relevant sensitivity/precision comparison).
