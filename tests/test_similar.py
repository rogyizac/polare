"""The past cases behind a line are the cases its counts come from: failed and held up, by breast density."""
import pandas as pd

from polare.agent.assist import brief_for_exam
from polare.agent.similar import CANCERS, MARKS, kind_of, similar_cases
from polare.data import geometry as geo


def _cards(pipe, n=120):
    unread = pipe.ledger.exams.loc[pipe.ledger.exams.status == "unread", "exam_id"]
    return [c for e in unread.head(n) for c in brief_for_exam(pipe.evaluator, e, pipe.profiles).cards]


def test_similar_marks_are_the_cases_behind_the_card(pipe):
    cards = _cards(pipe)
    assert cards
    for c in cards[:40]:
        sc = similar_cases(pipe.evaluator, c.model_id, MARKS, c.group)
        e = c.evidence[0]
        assert (sc.n, sc.k) == (e.n, round(e.value * e.n))            # the same counts the card quotes
        assert sum(d.n for d in sc.by_density) == sc.n and sum(d.k for d in sc.by_density) == sc.k
        assert sc.n_failed + sc.n_held == sc.n
        assert all(x.failed and not x.hits for x in sc.failed)        # failed = the mark was not on a cancer
        assert all(not x.failed and x.hits for x in sc.held)          # held up = it was


def test_past_cases_never_peek(pipe):
    """Every example comes from an exam whose 12-month follow-up has closed."""
    L = pipe.ledger
    matured = set(L.exams.loc[L.exams.status == "matured", "exam_id"])
    cutoff = (L.as_of - pd.Timedelta(days=L.followup_days)).date()
    for c in _cards(pipe)[:20]:
        sc = similar_cases(pipe.evaluator, c.model_id, MARKS, c.group)
        shown = sc.failed + sc.held
        assert {x.exam_id for x in shown} <= matured and all(x.exam_date <= cutoff for x in shown)


def test_density_filter_narrows_counts_and_examples(pipe):
    ev, group = pipe.evaluator, {"score_band": "low (<40)"}
    everything = similar_cases(ev, "model_a", MARKS, group)
    assert len(everything.by_density) >= 3
    for d in everything.by_density:
        one = similar_cases(ev, "model_a", MARKS, group, density=d.density)
        assert (one.k, one.n, one.density) == (d.k, d.n, d.density)
        assert all(x.density == d.density for x in one.failed + one.held)
        assert one.by_density == everything.by_density        # the per-density counts never depend on the filter


def test_why_gives_the_count_at_this_exams_density(pipe):
    seen = 0
    for c in _cards(pipe):
        row = next((r for r in c.why if r.label.startswith("At density ")), None)
        if row is None:
            continue
        one = similar_cases(pipe.evaluator, c.model_id, MARKS, c.group, density=row.label.removeprefix("At density "))
        assert row.text.startswith(f"{one.k} of {one.n:,} were on a cancer")
        seen += 1
    assert seen


def test_missed_and_marked_cancers(pipe):
    ev, types = pipe.evaluator, ["asymmetry", "architectural_distortion"]
    sc = similar_cases(ev, "model_a", CANCERS, {"finding_type": types})
    each = [ev.sensitivity("model_a", finding_type=t) for t in types]
    assert sc.n == sum(e.n for e in each) and sc.k == sum(round(e.value * e.n) for e in each)
    assert sc.failed and sc.held and (sc.failed_label, sc.held_label) == ("Missed", "Marked")
    for x in sc.failed + sc.held:
        assert bool(x.hits) == (not x.failed)                 # a marked cancer shows the mark that found it
        assert x.cancer_x is not None and geo.inside_tissue(x.view.value, x.cancer_x, x.cancer_y)


def test_every_local_line_can_show_its_cases(pipe):
    for model_id, prof in pipe.profiles.items():
        for s in prof.strengths + prof.weaknesses + prof.found_by_type:
            sc = similar_cases(pipe.evaluator, model_id, kind_of(s.metric), s.group)
            assert sc.n > 0 and sc.summary
            if s.metric != "fp_per_exam":                     # there s.n counts exams, not marks
                assert sc.n == s.n
        assert all(s.group is None for s in prof.changes + prof.priors)


def test_reported_site_is_inside_the_breast():
    for view in ("CC", "MLO"):
        for quadrant in ("upper outer", "upper inner", "lower outer", "lower inner"):
            for depth in (None, 0.0, 0.35, 1.0):
                assert geo.inside_tissue(view, *geo.reported_xy(view, quadrant, depth))
