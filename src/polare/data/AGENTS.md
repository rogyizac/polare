# data/ — owner: Rohan

Synthetic world + loaders. Also owns `../contracts.py`.

- `simulator.py`: patients screened ~annually 2023-01 → 2026-06, enriched cancer rate, radiologist reads,
  12-month outcomes, three vendor profiles with built-in blind spots and model updates (`VENDORS`).
  Benign "mimics" make AI and radiologist false positives coincide, so concordance isn't a perfect signal.
- `loaders.py`: `load_world()` → `World` of flat DataFrames. Every other module reads data only through this.

When editing
- Keep it deterministic for a given `--seed`; the demo script depends on specific exams.
- A new vendor = add a `VendorProfile` with a one-line `story` (shown in the "Simulated ground truth" tab).
- If you add a real-data adapter later, it must emit the same contract objects. Real data never enters git.
- After changing generation logic: `make data && make test`, then check the Vendor track record tab still
  shows the built-in stories (vendor_a dense calcs, vendor_b b-2.1 noise drop, vendor_c c-3.1 mass drop).
