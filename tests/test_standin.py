"""One dataset: synthetic records read on real images. Tested with invented images only.

The sample here is the invented one from test_vindr.py (drawn half-ellipses in the dataset's published
layout): a density B exam with no box, a density C exam with a mass boxed on the left on both views,
and a density D exam with calcifications boxed on the right on one view.
"""
from datetime import date

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from test_vindr import APP, IDENTIFIER, _html, build_sample, needs_cohort

from polare.contracts import AIMark, CaseExample
from polare.data import geometry as geo
from polare.data import standin, vindr
from polare.data.standin import Donor, Record

SITE = {"y_cc": 0.30, "y_mlo": 0.45, "t": 0.5}


@pytest.fixture(scope="module")
def sample_root(tmp_path_factory):
    return build_sample(tmp_path_factory.mktemp("standin"))


@pytest.fixture(scope="module")
def sample(sample_root):
    return vindr.load_sample(sample_root)


@pytest.fixture(scope="module")
def images(sample):
    return vindr.VindrImages(sample)


def _alias(sample, finding):
    return next(d.alias for d in standin.donors(sample) if d.finding == finding)


def _record(exam_id, density="B", cancer=None, side=None, implants=False, marks=2, age=55):
    return Record(exam_id=exam_id, density=density, age=age, cancer=cancer, side=side, implants=implants, marks=marks)


# ---------------------------------------------------------------- who borrows whose images

def test_donors_say_what_a_sample_exam_offers(sample):
    offered = {(d.density, d.boxed, d.finding, d.side) for d in standin.donors(sample)}
    assert offered == {("B", False, None, None), ("C", True, "mass", "L"), ("D", True, "calcification", "R")}
    assert all(d.alias.startswith("VinDr ") and not IDENTIFIER.search(repr(d)) for d in standin.donors(sample))


def test_pairing_shows_nothing_a_reader_would_see_contradicted():
    plain, mass, calc = (Donor("S1", "B", 50, False, None, None), Donor("S2", "C", 52, True, "mass", "L"),
                         Donor("S3", "D", 61, True, "calcification", "R"))
    records = [_record("no-cancer"), _record("no-marks", marks=0), _record("other-density", density="C"),
               _record("implants", implants=True), _record("mass-left", "C", "mass", "L"),
               _record("mass-right", "C", "mass", "R"), _record("calc-left", "D", "calcification", "L")]
    pairs = standin.pair([plain, mass, calc], records)
    assert pairs == {"no-cancer": "S1", "mass-left": "S2"}      # same density, with marks; the cancer on its box
    assert "S3" not in pairs.values()                           # no cancer of that type on that side: left out
    only_other = standin.pair([plain], [_record("other-density", density="C"), _record("implants", implants=True)])
    assert only_other == {"other-density": "S1"}                # no record of that density: the nearest one
    assert standin.pair([mass], [_record("no-cancer")]) == {}   # a boxed finding never gets a "no cancer" record


def test_guided_stories_take_their_sample_exam_first():
    plain = Donor("S1", "B", 50, False, None, None)
    records = [_record("ordinary"), _record("story", marks=0)]
    assert standin.pair([plain], records) == {"ordinary": "S1"}
    assert standin.pair([plain], records, {"A story": ["missing", "story"]}) == {"story": "S1"}
    two = standin.pair([plain, Donor("S2", "C", None, False, None, None)], records, {"A story": ["story"]})
    assert two == {"story": "S1", "ordinary": "S2"} and len(set(two.values())) == 2      # one record per sample exam


# ---------------------------------------------------------------- from the drawing onto the real view

def test_marks_always_end_up_inside_the_real_breast(sample, images):
    checked = 0
    for study in sample.studies:
        for laterality, view in vindr.PANELS:
            spot = standin.Placement(images.view(study.exam_id, laterality, view), view)
            for y in np.linspace(0.02, 0.98, 13):
                for x in np.linspace(0.0, 0.95, 11):
                    if not geo.inside_tissue(view, x, y):
                        continue
                    x2, y2, r2 = spot.mark(x, y, 0.12)
                    assert spot.inside(x2, y2) and standin.MIN_RADIUS <= r2 <= 0.12, (view, x, y, x2, y2, r2)
                    rim = [(x2 + 0.8 * r2 * np.cos(a), y2 + 0.8 * r2 * np.sin(a) / 1.25) for a in np.linspace(0, 6.2, 8)]
                    assert all(spot.inside(px, py) for px, py in rim) or r2 == standin.MIN_RADIUS
                    checked += 1
    assert checked > 500


def test_a_mark_on_the_records_cancer_lands_on_the_readers_box(sample, images):
    alias = _alias(sample, "mass")
    truth = {"E1": {"cancer": True, "laterality": "L", "finding_type": "mass", "site": SITE}}
    s = standin.StandIns(images, {"E1": alias}, truth)
    boxes = {b.view: b for b in images.boxes(alias)}
    for view in ("CC", "MLO"):
        sx, sy = geo.site_xy(SITE, view)
        box, spot = boxes[view], s.placement("E1", "L", view)
        x, y, r = spot.mark(sx + 0.02, sy - 0.01, 0.06)
        assert box.x0 <= x <= box.x1 and box.y0 <= y <= box.y1 and r <= 0.06       # on the box, and it fits
        far = spot.mark(sx, min(sy + 0.4, 0.95), 0.05)
        assert not (box.x0 <= far[0] <= box.x1 and box.y0 <= far[1] <= box.y1) and spot.inside(far[0], far[1])
        assert not s.placement("E1", "R", view).anchors                              # the other breast has none
    points = s.cancer_points("E1")
    assert all(boxes[v].x0 <= points[v][0] <= boxes[v].x1 and boxes[v].y0 <= points[v][1] <= boxes[v].y1 for v in points)
    wrong_type = standin.StandIns(images, {"E1": alias}, {"E1": {**truth["E1"], "finding_type": "calcification"}})
    assert not wrong_type.placement("E1", "L", "CC").anchors                         # only a box of the same type


def test_two_models_on_one_spot_stay_together(sample, images):
    plain = next(d.alias for d in standin.donors(sample) if not d.boxed)
    spot = standin.Placement(images.view(plain, "L", "CC"), "CC")
    a, b = spot.mark(0.40, 0.40, 0.04), spot.mark(0.42, 0.42, 0.10)
    assert np.hypot(a[0] - b[0], (a[1] - b[1]) * 1.25) < 0.08


def test_only_the_position_of_a_mark_changes(sample, images):
    plain = next(d.alias for d in standin.donors(sample) if not d.boxed)
    s = standin.StandIns(images, {"E9": plain}, {})
    marks = pd.DataFrame([{"exam_id": "E9", "model_id": "model_a", "mark_id": "m1", "laterality": "R", "view": "MLO",
                           "x": 0.5, "y": 0.6, "radius": 0.05, "score": 71.0, "finding_type": "mass"},
                          {"exam_id": "E9", "model_id": "model_b", "mark_id": "m2", "laterality": "L", "view": "CC",
                           "x": 0.3, "y": 0.3, "radius": 0.12, "score": 30.0, "finding_type": "unknown"}])
    moved = s.place_marks("E9", marks)
    same = [c for c in marks.columns if c not in ("x", "y", "radius")]
    assert moved[same].equals(marks[same]) and list(moved.columns) == list(marks.columns)
    assert not moved[["x", "y"]].equals(marks[["x", "y"]]) and marks.x.tolist() == [0.5, 0.3]   # the ledger's copy is untouched
    assert s.cancer_points("E9") == {} and not s.has("E1")


def test_the_summary_prints_counts_only(sample, images):
    alias = _alias(sample, "mass")
    truth = {"E1": {"cancer": True, "laterality": "L", "finding_type": "mass", "site": SITE}}
    s = standin.StandIns(images, {"E1": alias}, truth)
    sx, sy = geo.site_xy(SITE, "CC")
    marks = pd.DataFrame([{"exam_id": "E1", "laterality": "L", "view": "CC", "x": sx, "y": sy, "radius": 0.05},
                          {"exam_id": "E1", "laterality": "R", "view": "CC", "x": 0.4, "y": 0.6, "radius": 0.05}])
    lines = standin.summary(s, marks)
    assert "marks placed: 2, inside the breast: 2 of 2" in lines and "inside the box: 1 of 1" in lines[-1]
    assert not any(IDENTIFIER.search(line) or alias in line for line in lines)


def test_real_images_are_for_a_reader_on_this_machine_only():
    assert standin.local(None) and standin.local("127.0.0.1") and standin.local("::1")
    assert not standin.local("192.168.1.20") and not standin.local("10.0.0.7")


# ---------------------------------------------------------------- past cases borrow a view each

def _example(exam_id, side="L", view="CC", density="C", cancer=None, hits=(), marks=1):
    drawn = [AIMark(mark_id=f"m{i}", laterality=side, view=view, x=0.45, y=0.30 + 0.25 * i, radius=0.06, score=60,
                    finding_type="mass") for i in range(marks)]
    return CaseExample(exam_id=exam_id, exam_date=date(2025, 5, 1), age=60, density=density, laterality=side, view=view,
                       marks=drawn, hits=list(hits), cancer_x=0.45 if cancer else None, cancer_y=0.30 if cancer else None,
                       cancer_type=cancer, failed=not hits, caption="c", outcome="o")


def test_a_gallery_lends_each_example_a_fitting_view_and_spreads_them(sample, images):
    s = standin.StandIns(images, {}, {})
    mass, plain = _alias(sample, "mass"), next(d.alias for d in standin.donors(sample) if not d.boxed)
    loans = s.lend([_example("a"), _example("b"), _example("c"), _example("d", cancer="mass", hits=["m0"]),
                    _example("e", side="R", cancer="mass"), _example("f", view="MLO", cancer="calcification")])
    assert all(loan.alias == plain and not loan.boxed for loan in loans[:3])       # no cancer: a view with no box
    assert (loans[0].side, loans[1].side) == ("L", "R")                            # the other breast before a repeat
    assert (loans[3].alias, loans[3].side, loans[3].boxed) == (mass, "L", True)    # a cancer: the readers' box
    assert (loans[4].alias, loans[4].side, loans[4].boxed) == (mass, "L", True)    # lent across sides when needed
    assert not loans[5].boxed and loans[5].alias == plain                          # no box of that type on that view
    two = s.lend([_example("g", cancer="mass"), _example("h", cancer="mass")])
    assert [loan.boxed for loan in two] == [True, False]                           # a free picture before a repeat


def test_a_past_case_is_drawn_on_the_view_lent_to_it(sample, images):
    s = standin.StandIns(images, {}, {})
    ex = _example("d", cancer="mass", hits=["m0"], marks=2)
    loan = s.lend([ex])[0]
    box = next(b for b in images.boxes(loan.alias) if (b.laterality, b.view) == (loan.side, "CC"))
    marks, cancer = s.place_example(ex, loan)
    assert box.x0 <= marks[0].x <= box.x1 and box.y0 <= marks[0].y <= box.y1       # the mark that was on the cancer
    assert box.x0 <= cancer[0] <= box.x1 and box.y0 <= cancer[1] <= box.y1
    assert s._lent(loan, "CC").inside(marks[1].x, marks[1].y) and [m.mark_id for m in marks] == ["m0", "m1"]
    assert (ex.marks[0].x, ex.marks[0].y) == (0.45, 0.30)                          # the example itself is untouched
    plain = _example("a", marks=1)
    placed, none = s.place_example(plain, s.lend([plain])[0])
    assert none is None and len(placed) == 1
    assert s.example_view(loan, "CC").shape == images.view(loan.alias, loan.side, "CC").shape


def _pixels(grid: np.ndarray, step: int, shape: tuple[int, int], grow: int = 0) -> np.ndarray:
    """A coarse grid as a pixel mask of the panel, optionally widened by `grow` cells on every side."""
    for _ in range(grow):
        wider = grid.copy()
        wider[1:, :] |= grid[:-1, :]
        wider[:-1, :] |= grid[1:, :]
        wider[:, 1:] |= grid[:, :-1]
        wider[:, :-1] |= grid[:, 1:]
        grid = wider
    mask = np.zeros(shape, dtype=bool)
    fine = grid.repeat(step, axis=0).repeat(step, axis=1)[:shape[0], :shape[1]]
    mask[:fine.shape[0], :fine.shape[1]] = fine
    return mask


def test_a_lent_view_shows_nothing_outside_the_breast(sample):
    uncropped = vindr.VindrImages(sample, crop=False)       # keeps the burned-in view marker of the invented image
    alias = next(d.alias for d in standin.donors(sample) if not d.boxed)
    panel = uncropped.view(alias, "L", "CC")
    solid, step = standin.sim.breast_outline(panel)
    breast, nearby = _pixels(solid, step, panel.shape), _pixels(solid, step, panel.shape, grow=4)
    assert (panel[~nearby] > 100).any()                     # the marker sits in the air before
    cleared = standin.clean(panel)
    assert not (cleared[~nearby] > 100).any()               # and is gone after
    assert (cleared[breast] == panel[breast]).all()         # the breast itself is untouched


# ---------------------------------------------------------------- the app: one dataset

def _open(monkeypatch, root, **env):
    monkeypatch.setenv(vindr.ENV_ROOT, str(root))
    for name in ("POLARE_DATA_SOURCE", "POLARE_IMAGES"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, at.exception
    return at


@needs_cohort
def test_the_reading_list_is_one_record_per_sample_exam(sample_root, sample, monkeypatch):
    at = _open(monkeypatch, sample_root)
    assert not any(r.label == "Data source" for r in at.radio)              # one dataset: nothing to switch
    listed = at.dataframe[0].value
    assert 1 <= len(listed) <= len(sample.studies) and listed.Exam.is_unique
    assert "unread screening exams" in _html(at) and standin.FOOTER in _html(at) and "VinDr-Mammo stand-in" in _html(at)
    assert next(t for t in at.toggle if t.label.startswith("LLM wording")).disabled

    next(t for t in at.toggle if t.label == "AI outputs").set_value(True).run()
    next(t for t in at.toggle if t.label == "Polare check").set_value(True).run()
    next(t for t in at.toggle if t.label == "Reveal 12-month outcome").set_value(True).run()
    assert not at.exception, at.exception
    page = _html(at)
    assert ">Simulated<" in page and "Model A mark, simulated" in page and '<details class="pl-why">' in page
    assert "not to the person in the image" in page and not IDENTIFIER.search(page)
    next(b for b in at.button if b.label == "See similar cases").click().run()
    assert not at.exception, at.exception
    assert standin.PAST_CASES_NOTE in _html(at) and "All densities" in _html(at)
    assert "· simulated" in _html(at) and "placed on the image" in _html(at)      # the gallery is on real views too


@needs_cohort
def test_guided_cases_come_from_the_paired_reading_list(sample_root, monkeypatch):
    at = _open(monkeypatch, sample_root)
    listed = set(at.dataframe[0].value.Exam)
    cases = next(s for s in at.selectbox if s.label == "Guided cases")
    for name in cases.options:
        cases.set_value(name).run()
        assert not at.exception, at.exception
        assert at.session_state.exam_id in listed


@needs_cohort
def test_the_drawings_stay_when_asked_for(sample_root, monkeypatch):
    at = _open(monkeypatch, sample_root, POLARE_IMAGES="synthetic")
    assert len(at.dataframe[0].value) > 100 and standin.FOOTER not in _html(at)
    assert "VinDr-Mammo stand-in" not in _html(at) and "Synthetic data and placeholder models" in _html(at)
