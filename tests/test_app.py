"""Smoke test: every page renders without an exception on the generated data."""
import pytest
from streamlit.testing.v1 import AppTest

from polare.data.loaders import DEFAULT_DIR

pytestmark = pytest.mark.skipif(not (DEFAULT_DIR / "exams.jsonl").exists(), reason="run `make data` first")

APP = str(DEFAULT_DIR.parent / "app" / "streamlit_app.py")
PAGE = """
import sys
from pathlib import Path
root = Path({root!r})
sys.path[:0] = [str(root / "src"), str(root / "app")]
import theme
from views import {module}
theme.inject()
{module}.render()
"""


def test_main_page_and_reading_flow():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, at.exception
    ai = next(t for t in at.toggle if t.label == "AI outputs")
    ai.set_value(True).run()
    polare = next(t for t in at.toggle if t.label == "Polare check")
    polare.set_value(True).run()
    assert not at.exception, at.exception


def test_nudge_opens_the_ai_overlay():
    at = AppTest.from_file(APP, default_timeout=180).run()
    cases = next(s for s in at.selectbox if s.label == "Guided cases")
    cases.set_value("Both models agree on a finding").run()
    button = next(b for b in at.button if b.label == "Show AI outputs")
    button.click().run()
    assert not at.exception, at.exception
    assert next(t for t in at.toggle if t.label == "Polare check").value is True


def test_each_mark_shows_one_line_with_the_counts_behind_why():
    at = AppTest.from_file(APP, default_timeout=180).run()
    next(s for s in at.selectbox if s.label == "Guided cases").set_value("Many marks, all low yield").run()
    next(t for t in at.toggle if t.label == "AI outputs").set_value(True).run()
    next(t for t in at.toggle if t.label == "Polare check").set_value(True).run()
    assert not at.exception, at.exception
    page = "\n".join(h.proto.body for h in at.get("html"))
    assert page.count('<details class="pl-why">') >= 3 and '<div class="pl-line">' in page
    assert "similar Model" not in page          # the long sentence with its counts is no longer shown first


def test_similar_cases_open_from_a_mark():
    at = AppTest.from_file(APP, default_timeout=180).run()
    next(s for s in at.selectbox if s.label == "Guided cases").set_value("Implants and Grad-CAM hot spots").run()
    next(t for t in at.toggle if t.label == "AI outputs").set_value(True).run()
    next(t for t in at.toggle if t.label == "Polare check").set_value(True).run()
    next(b for b in at.button if b.label == "See similar cases").click().run()
    assert not at.exception, at.exception
    page = "\n".join(h.proto.body for h in at.get("html"))
    assert "All densities" in page and "Not on a cancer" in page and "(this exam)" in page


@pytest.mark.parametrize("module", ["model_profiles", "data_curation", "parameters", "evidence"])
def test_page_renders(module):
    at = AppTest.from_string(PAGE.format(root=str(DEFAULT_DIR.parent), module=module), default_timeout=180).run()
    assert not at.exception, at.exception
