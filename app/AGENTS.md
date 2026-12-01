# app/ — owner: Teammate 4

Streamlit demo. `make app` → http://localhost:8501

Tabs: Reading room (worklist, mark map, trust cards, blind-spot warnings, reveal-outcome toggle),
Vendor track record (scorecard, trends with model-version markers, sensitivity table), Simulated ground truth.

Rules
- Call `assist()` and `Ledger` — don't compute metrics in the UI.
- White background, hardcoded hex colors only. Trust: high #1a7f37, moderate #9a6700, low #8c959f.
- Keep "Synthetic data · anonymized vendors · decision support only" visible.
- The demo must work offline (rules mode) — conference Wi-Fi is unreliable.
- Ideas: a 90-second scripted demo path through 3 exams (one true cancer with concordant high-trust marks, one
  noisy vendor_b exam where everything is low-trust, one dense-breast exam with a vendor_a calcification blind spot).
