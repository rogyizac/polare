from polare.ledger.metrics import wilson


def test_wilson_bounds():
    lo, hi = wilson(5, 10)
    assert 0 < lo < 0.5 < hi < 1
    assert wilson(0, 0) == (0.0, 1.0)


def test_no_peeking(ledger):
    cutoff = ledger.as_of - __import__("pandas").Timedelta(days=ledger.followup_days)
    assert ledger.marks.exam_date.max() <= cutoff


def test_rediscovers_vendor_a_dense_calc_blind_spot(ledger):
    dense = ledger.sensitivity("vendor_a", finding_type="calcification", dense=True)
    fatty = ledger.sensitivity("vendor_a", finding_type="calcification", dense=False)
    assert fatty.value - dense.value > 0.2


def test_rediscovers_vendor_b_noise_drop(ledger):
    ts = ledger.time_series("vendor_b").set_index("model_version")
    assert ts.loc["b-2.0", "fp_per_exam"].mean() > 1.5 * ts.loc["b-2.1", "fp_per_exam"].mean()


def test_concordance_is_informative(ledger):
    m = ledger.marks
    assert m[m.vendor_concordance >= 2].hit.mean() > 5 * m[m.vendor_concordance == 1].hit.mean()
