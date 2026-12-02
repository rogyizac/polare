"""Shared, cached state for every page. The UI never touches raw files or computes a metric:
it reads a `Pipeline` (data layer + agent layer output) and asks the agent for briefs."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import viewer
from polare import overlay
from polare.agent import llm
from polare.agent.agent import assist
from polare.agent.similar import similar_cases
from polare.contracts import AIMark, CaseExample, ExamBrief, ExamContext, Parameter, SimilarCases, TrustLevel
from polare.data import parameters as P
from polare.data import standin, vindr, vindr_marks
from polare.data.images import SyntheticImages
from polare.data.loaders import DEFAULT_DIR, World, load_world
from polare.pipeline import Pipeline, build

DATA_DIR = DEFAULT_DIR
PANELS = [("R", "CC"), ("L", "CC"), ("R", "MLO"), ("L", "MLO")]


@st.cache_resource(show_spinner="Loading the record…")
def world() -> World:
    if not (DATA_DIR / "exams.jsonl").exists():
        st.error("No data yet. Run `make data` first.")
        st.stop()
    return load_world(DATA_DIR)


@st.cache_resource(show_spinner="Curating the ledger and evaluating the models…")
def _pipeline(as_of: str, params_json: str) -> Pipeline:
    params = [Parameter.model_validate(d) for d in json.loads(params_json)]
    return build(world=world(), as_of=as_of, parameters=params)


def params_json(extra: list[Parameter] | None = None) -> str:
    params = P.all_parameters(P.load_custom(DATA_DIR) + list(extra or []))
    return json.dumps([p.model_dump(mode="json") for p in params], sort_keys=True)


def as_of() -> str:
    return str(st.session_state.get("as_of") or world().last_exam_date.date())


def current(extra: list[Parameter] | None = None) -> Pipeline:
    """The pipeline for the chosen date and registered parameters (plus optional unsaved ones)."""
    return _pipeline(as_of(), params_json(extra))


def use_llm() -> bool:
    """Never while the local VinDr-Mammo sample is in use: it is rules-only and stays on this machine."""
    return (bool(st.session_state.get("use_llm", False)) and llm.is_configured()
            and not vindr_mode() and not paired())


def brief(p: Pipeline, exam_id: str) -> ExamBrief:
    cache = st.session_state.setdefault("_briefs", {})
    key = (as_of(), P.fingerprint(p.ledger.parameters), exam_id, use_llm())
    if key not in cache:
        cache[key] = assist(p.evaluator, exam_id, p.profiles, use_llm=use_llm())
    return cache[key]


# ---------------------------------------------------------------- images

@st.cache_resource
def images() -> SyntheticImages:
    return SyntheticImages(world().sim_truth())


def view_uri(exam_id: str, laterality: str, view: str) -> str:
    """One view of an exam as a JPEG data URI: the real view that stands in for it when the exam is
    on the paired reading list, otherwise the drawing."""
    s = standins()
    if s is not None and s.has(exam_id):
        return _vindr_uri(*_vindr_key(), s.pairs[exam_id], laterality, view)
    return _drawn_uri(exam_id, laterality, view)


@st.cache_data(show_spinner=False, max_entries=400)
def _drawn_uri(exam_id: str, laterality: str, view: str) -> str:
    """One drawn view as a JPEG data URI, mirrored for the right breast so the pair hangs back to back."""
    arr = images().view(exam_id, laterality, view)
    if laterality == "R":
        arr = arr[:, ::-1]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@st.cache_data(show_spinner=False, max_entries=600)
def _thumb(exam_id: str, laterality: str, view: str, model_id: str, marks_json: str,
           cancer_xy: tuple[float, float] | None) -> bytes:
    marks = [AIMark.model_validate(m) for m in json.loads(marks_json)]
    img = viewer.thumbnail(images().view(exam_id, laterality, view), laterality, view, marks, model_id, cancer_xy)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=86)
    return buf.getvalue()


def thumb(example: CaseExample, model_id: str) -> bytes:
    """One past case as a JPEG: the view, the model's marks and, if there was a cancer, its reported area."""
    marks = json.dumps([m.model_dump(mode="json") for m in example.marks])
    spot = None if example.cancer_x is None else (example.cancer_x, example.cancer_y)
    return _thumb(example.exam_id, example.laterality.value, example.view.value, model_id, marks, spot)


@st.cache_data(show_spinner=False, max_entries=600)
def _lent_thumb(root: str, stamp: float, as_of_date: str, params: str, alias: str, side: str, boxed: bool,
                example_json: str, model_id: str) -> bytes:
    """One past case on the real view lent to it, at the size of a drawn thumbnail. In memory only."""
    s, ex = _standins(root, stamp, as_of_date, params), CaseExample.model_validate_json(example_json)
    loan = standin.Loan(alias, side, boxed)
    marks, cancer = s.place_example(ex, loan)
    small = np.asarray(Image.fromarray(s.example_view(loan, ex.view.value)).resize((400, 500), Image.LANCZOS))
    img = viewer.thumbnail(small, ex.laterality.value, ex.view.value, marks, model_id, cancer,
                           image_label=standin.THUMB_LABEL)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=86)
    return buf.getvalue()


def thumbs(examples: list[CaseExample], model_id: str) -> list[bytes]:
    """One JPEG per past case of a gallery, in order. With the paired reading list on, each example
    borrows a real view, spread over the sample so a picture is not repeated while another is free."""
    s = standins()
    if s is None:
        return [thumb(ex, model_id) for ex in examples]
    return [_lent_thumb(*_vindr_key(), as_of(), params_json(), loan.alias, loan.side, loan.boxed,
                        ex.model_dump_json(), model_id) for ex, loan in zip(examples, s.lend(examples))]


# ---------------------------------------------------------------- past cases

def similar(p: Pipeline, model_id: str, kind: str, group: dict, density: str | None = None) -> SimilarCases:
    return similar_cases(p.evaluator, model_id, kind, group, density=density)


# ---------------------------------------------------------------- worklist

def _unread(p: Pipeline) -> pd.DataFrame:
    L = p.ledger
    wl = L.exams[L.exams.status == "unread"].sort_values(["exam_date", "exam_id"], ascending=[False, True])
    return wl.reset_index(drop=True)


def worklist(p: Pipeline) -> pd.DataFrame:
    """Today's reading list: every unread exam, or, with the local sample on this machine, the one
    record paired with each sample exam (see data/standin.py)."""
    wl, s = _unread(p), standins()
    if s is None:
        return wl
    listed = wl[wl.exam_id.isin(s.pairs)]
    return listed.iloc[listed.exam_id.map(s.pairs).argsort(kind="stable")].reset_index(drop=True)


@st.cache_data(show_spinner="Preparing guided cases…")
def _story_frame(as_of_date: str, params: str) -> pd.DataFrame:
    """One row per unread exam with what the guided stories look for. Demo helper only: it peeks at
    the simulator's answer key to find instructive exams, which the product itself never does."""
    p = _pipeline(as_of_date, params)
    L, truth = p.ledger, world().sim_truth()
    rows = []
    for e in _unread(p).exam_id:
        b = assist(p.evaluator, e, p.profiles, use_llm=False)
        attrs, scene = L.exam(e), truth.get(e, {})
        marks = L.marks[L.marks.exam_id == e]
        levels = [c.trust_level for c in b.cards]
        a = marks[marks.model_id == "model_a"]
        rows.append({
            "density": str(attrs["density"]), "age": int(attrs["age"]),
            "implants": bool(scene.get("implants")) or attrs["implants"] == "yes",
            "cancer_type": scene.get("finding_type") if scene.get("cancer") else None,
            "cancer_side": scene.get("laterality") if scene.get("cancer") else None,
            "exam_id": e, "cancer": bool(truth.get(e, {}).get("cancer")), "n": len(b.cards),
            "top": max((c.trust_score for c in b.cards), default=0.0), "nudge": b.nudge is not None,
            "high": sum(lv == TrustLevel.HIGH for lv in levels), "low": sum(lv == TrustLevel.LOW for lv in levels),
            "both": bool((marks.agreement == "both").any()), "a_marks": len(a),
            "a_calc_only": bool(((a.finding_type == "calcification") & (a.agreement == "only") & (a.score >= 55)).any()),
            "scar_mark": attrs["post_surgical"] == "yes" and bool((a.finding_type == "architectural_distortion").any()),
            "implant_spots": attrs["implants"] == "yes" and int((marks.model_id == "model_b").sum()) >= 2,
            "dense": str(attrs["density_group"]).startswith("dense"),
        })
    return pd.DataFrame(rows)


def _stories(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The guided stories and the exams that tell each one, best first."""
    return {
        "Both models agree on a finding": d[d.cancer & d.both & d.nudge].sort_values("top", ascending=False),
        "Many marks, all low yield": d[~d.cancer & (d.n >= 3) & (d.low == d.n)].sort_values("n", ascending=False),
        "One model marks, the other is silent": d[d.a_calc_only & ~d.both],
        "A scar that draws marks": d[~d.cancer & d.scar_mark].sort_values("high"),
        "Implants and Grad-CAM hot spots": d[~d.cancer & d.implant_spots],
        "A cancer one model did not mark": d[d.cancer & (d.a_marks == 0)],
    }


def guided_cases(as_of_date: str, params: str) -> dict[str, str]:
    """A few teaching cases from today's reading list (see `_story_frame` for the caveat)."""
    d = _story_frame(as_of_date, params)
    d = d[d.exam_id.isin(set(worklist(_pipeline(as_of_date, params)).exam_id))]
    return {label: sub.exam_id.iloc[0] for label, sub in _stories(d).items() if len(sub)}


# ---------------------------------------------------------------- one dataset: real images for the reading list

def local_client() -> bool:
    """True when the browser is on this machine. The sample's images are shown to no other."""
    try:
        ip = st.context.ip_address
    except Exception:
        return False
    return standin.local(ip if isinstance(ip, str) else None)   # only a real connection reports a string


def paired() -> bool:
    """Synthetic records on real images: on when the local sample is here and so is the reader.
    POLARE_IMAGES=synthetic keeps the drawings (for a screenshot, a recording or a shared screen)."""
    if os.environ.get("POLARE_IMAGES", "").strip().lower() == "synthetic" or vindr_mode():
        return False
    return vindr.available() and local_client()


@st.cache_resource(show_spinner="Pairing the records with the local images…")
def _standins(root: str, stamp: float, as_of_date: str, params: str) -> standin.StandIns:
    sample, real = _vindr(root, stamp)
    d = _story_frame(as_of_date, params)
    records = [standin.Record(exam_id=r.exam_id, density=r.density, age=r.age,
                              cancer=r.cancer_type if r.cancer else None, side=r.cancer_side if r.cancer else None,
                              implants=r.implants, marks=r.n) for r in d.itertuples()]
    stories = {name: list(sub.exam_id) for name, sub in _stories(d).items()}
    pairs = standin.pair(standin.donors(sample), records, stories)
    return standin.StandIns(real, pairs, world().sim_truth(),
                            panel=lambda alias, laterality, view: _vindr_panel(root, stamp, alias, laterality, view))


def standins() -> standin.StandIns | None:
    """The paired reading list for today's date, or None when the app shows drawings."""
    return _standins(*_vindr_key(), as_of(), params_json()) if paired() else None


def real_image(exam_id: str) -> bool:
    s = standins()
    return s is not None and s.has(exam_id)


def on_image(exam_id: str, marks: pd.DataFrame) -> pd.DataFrame:
    """The exam's marks where the viewer should draw them: moved onto the real views for a paired exam."""
    s = standins()
    return s.place_marks(exam_id, marks) if s is not None and s.has(exam_id) else marks


def cancer_points(exam_id: str) -> dict[str, tuple[float, float]]:
    s = standins()
    return s.cancer_points(exam_id) if s is not None and s.has(exam_id) else {}


# ---------------------------------------------------------------- local VinDr-Mammo sample (opt-in)

SOURCES = {"synthetic": "Synthetic cohort", "vindr": "VinDr-Mammo sample"}


def vindr_available() -> bool:
    """True when a sample folder is configured (POLARE_VINDR_ROOT or real_data/vindr-mammo) and complete."""
    return vindr.available()


def default_source() -> str:
    wanted = os.environ.get("POLARE_DATA_SOURCE", "synthetic").strip().lower()
    return "vindr" if wanted == "vindr" and vindr_available() else "synthetic"


def vindr_mode() -> bool:
    chosen = st.session_state.get("data_source") or default_source()
    return chosen == "vindr" and vindr_available()


@st.cache_resource(show_spinner="Reading the local VinDr-Mammo sample…")
def _vindr(root: str, stamp: float) -> tuple[vindr.VindrSample, vindr.VindrImages]:
    sample = vindr.load_sample(Path(root))
    return sample, vindr.VindrImages(sample)


def _vindr_key() -> tuple[str, float]:
    """The sample folder and the age of its reports file, so regenerated reports are picked up."""
    root = vindr.sample_root()
    saved = root / vindr.reports.REPORTS_FILE
    return str(root), saved.stat().st_mtime if saved.exists() else 0.0


def vindr_sample() -> vindr.VindrSample:
    return _vindr(*_vindr_key())[0]


@st.cache_data(show_spinner="Reading the images…", max_entries=96)
def _vindr_panel(root: str, stamp: float, exam_id: str, laterality: str, view: str):
    """One view in the canonical frame, held in memory only: nothing is written to disk."""
    return _vindr(root, stamp)[1].view(exam_id, laterality, view)


@st.cache_data(show_spinner=False, max_entries=96)
def _vindr_uri(root: str, stamp: float, exam_id: str, laterality: str, view: str) -> str:
    arr = _vindr_panel(root, stamp, exam_id, laterality, view)
    if laterality == "R":
        arr = arr[:, ::-1]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def vindr_view_uri(exam_id: str, laterality: str, view: str) -> str:
    """One view of a sample exam as a JPEG data URI, held in memory only: nothing is written to disk."""
    return _vindr_uri(*_vindr_key(), exam_id, laterality, view)


def vindr_boxes(exam_id: str) -> list[vindr.ReferenceBox]:
    return _vindr(*_vindr_key())[1].boxes(exam_id)


def vindr_assist(p: Pipeline, exam_id: str) -> tuple[ExamBrief, pd.DataFrame]:
    """Simulated AI marks for a sample exam and how Polare would read them: the brief and the marks.

    The marks are simulated (data/vindr_marks.py) and the history behind every line is the synthetic
    cohort's. Rules only: no LLM, nothing stored, and the marks never enter the ledger.
    """
    key = _vindr_key()
    cache = st.session_state.setdefault("_vindr_briefs", {})
    cache_key = (key, as_of(), P.fingerprint(p.ledger.parameters), exam_id)
    if cache_key not in cache:
        sample, images = _vindr(*key)
        panels = {panel: _vindr_panel(*key, exam_id, *panel) for panel in vindr.PANELS}
        attributes, provenance = vindr.study_context(sample.study(exam_id))
        outputs = vindr_marks.simulate(exam_id, panels, images.boxes(exam_id), attributes.get("density", ""),
                                       p.ledger.as_of.date())
        context = ExamContext(exam_id=exam_id, attributes=attributes, provenance=provenance)
        cache[cache_key] = overlay.brief(p, outputs, context, vindr_marks.CARD_ROWS)
    return cache[cache_key]
