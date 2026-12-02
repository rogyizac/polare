"""Local VinDr-Mammo sample mode, tested against the public schema with invented data only.

Nothing here comes from the dataset: the identifiers are hashes of made-up strings, the "images"
are drawn half-ellipses, and the tables are written by this file in the dataset's published layout.
"""
import csv
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from polare.data import vindr
from polare.data import vindr_reports as reports
from polare.data.loaders import DEFAULT_DIR

ROOT = DEFAULT_DIR.parent
APP = str(ROOT / "app" / "streamlit_app.py")
needs_cohort = pytest.mark.skipif(not (DEFAULT_DIR / "exams.jsonl").exists(), reason="run `make data` first")
H, W = 140, 100
LESION = (30, 60, 40, 72)          # x0, y0, x1, y1 with the chest wall on the left
IDENTIFIER = re.compile(r"[0-9a-f]{32}")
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


def _id(text: str) -> str:
    return hashlib.md5(f"invented-{text}".encode()).hexdigest()


def _picture(laterality: str, lesion: bool, photometric: str) -> np.ndarray:
    """A drawn breast: half-ellipse on the chest wall, an optional bright square, a view marker in the air."""
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.where(xx < 60 * np.sqrt(np.clip(1 - ((yy - 70) / 60) ** 2, 0, None)), 1500, 0)
    if lesion:
        x0, y0, x1, y1 = LESION
        img[y0:y1, x0:x1] = 3500
    img[5:10, 85:95] = 4000                      # burned-in marker, far from the breast
    if laterality == "R":                        # right breast is stored with the chest wall on the right
        img = img[:, ::-1]
    return (4095 - img if photometric == "MONOCHROME1" else img).astype(np.uint16)


def _write_dicom(path: Path, pixels: np.ndarray, photometric: str, laterality: str, view: str) -> None:
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID, ds.Modality = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID, "MG"
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.ImageLaterality, ds.ViewPosition = laterality, view
    ds.WindowCenter, ds.WindowWidth = 2048, 4096
    ds.PixelData = pixels.astype("<u2").tobytes()
    if int(pydicom.__version__.split(".")[0]) >= 3:
        ds.save_as(path, enforce_file_format=True)
    else:
        ds.is_little_endian, ds.is_implicit_VR = True, False
        ds.save_as(path, write_like_original=False)


STUDIES = [   # density, age, photometric, {(side, view): label}, recorded BI-RADS per side
    {"density": "B", "age": "", "photometric": "MONOCHROME2", "findings": {}, "birads": {"R": 1, "L": 1}},
    {"density": "C", "age": "052Y", "photometric": "MONOCHROME1",
     "findings": {("L", "CC"): "Mass", ("L", "MLO"): "Mass"}, "birads": {"R": 1, "L": 4}},
    {"density": "D", "age": "061Y", "photometric": "MONOCHROME2",
     "findings": {("R", "CC"): "Suspicious Calcification"}, "birads": {"R": 3, "L": 2}},
]


def build_sample(root: Path, studies=STUDIES) -> Path:
    """Write a sample folder in the published VinDr-Mammo layout, then its synthetic reports."""
    breast, finding, meta = [], [], []
    for n, spec in enumerate(studies):
        study = _id(f"study-{n}")
        (root / "images" / study).mkdir(parents=True)
        for side, view in sorted(reports.VIEWS):
            image = _id(f"image-{n}-{side}-{view}")
            label = spec["findings"].get((side, view))
            _write_dicom(root / "images" / study / f"{image}.dicom", _picture(side, bool(label), spec["photometric"]),
                         spec["photometric"], side, view)
            common = {"study_id": study, "series_id": _id(f"series-{n}-{side}-{view}"), "image_id": image,
                      "laterality": side, "view_position": view, "height": H, "width": W,
                      "breast_birads": f"BI-RADS {spec['birads'][side]}", "breast_density": f"DENSITY {spec['density']}"}
            breast.append({**common, "split": "training"})
            x0, y0, x1, y1 = LESION
            if side == "R":                      # the box is given in stored pixels, so it is mirrored too
                x0, x1 = W - x1, W - x0
            finding.append({**common, "finding_categories": str([label or "No Finding"]),
                            "finding_birads": f"BI-RADS {spec['birads'][side]}" if label else "",
                            "xmin": float(x0) if label else "", "ymin": float(y0) if label else "",
                            "xmax": float(x1) if label else "", "ymax": float(y1) if label else "",
                            "split": "training"})
            meta.append([image, common["series_id"], image, spec["age"], view, side, spec["photometric"], H, W])
    for name, rows in (("breast-level_annotations.csv", breast), ("finding_annotations.csv", finding)):
        with (root / name).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (root / "metadata.csv").open("w", newline="") as file:   # the published table repeats this header
        writer = csv.writer(file)
        writer.writerow(["SOP Instance UID", "Series Instance UID", "SOP Instance UID", "Patient's Age",
                         "View Position", "Image Laterality", "Photometric Interpretation", "Rows", "Columns"])
        writer.writerows(meta)
    reports.write(root)
    return root


@pytest.fixture(scope="module")
def sample_root(tmp_path_factory) -> Path:
    return build_sample(tmp_path_factory.mktemp("vindr"))


@pytest.fixture(scope="module")
def sample(sample_root) -> vindr.VindrSample:
    return vindr.load_sample(sample_root)


# ---------------------------------------------------------------- geometry

def test_boxes_follow_the_image_through_mirror_crop_and_resize():
    t = vindr.ViewTransform(src_h=200, src_w=100, flip=True, crop=(0, 20, 80, 180), scale=2.0,
                            off_x=0.0, off_y=10.0, out_h=400, out_w=200)
    assert t.point(100, 20) == pytest.approx((0.0, 10 / 400))                   # chest-wall corner of the crop
    assert t.box(60, 60, 80, 100) == pytest.approx((0.2, 0.225, 0.4, 0.425))    # mirrored, cropped, scaled, padded
    plain = vindr.ViewTransform(200, 100, False, (0, 0, 100, 200), 1.0, 0.0, 0.0, 200, 100)
    assert plain.box(10, 20, 30, 40) == pytest.approx((0.1, 0.1, 0.3, 0.2))


def test_the_crop_ignores_view_markers_and_keeps_the_whole_breast():
    arr = _picture("L", False, "MONOCHROME2") / 4095
    extent = vindr.tissue_extent(arr)
    assert not extent.flip and 58 <= extent.x1 <= 62 and extent.y0 <= 12 and extent.y1 >= 128   # marker at x 85-95 ignored
    assert vindr.tissue_extent(arr[:, ::-1]).flip                                # chest wall on the right: mirror it


def test_right_and_left_views_share_one_scale(sample):
    images = vindr.VindrImages(sample, height=280, width=200)
    exam = sample.ids()[1]
    right, left = images.transform(exam, "R", "CC"), images.transform(exam, "L", "CC")
    assert right.flip and not left.flip
    assert right.scale == left.scale and right.crop == left.crop


# ---------------------------------------------------------------- pixels

def test_both_photometric_interpretations_come_out_bright_on_dark(sample):
    images = vindr.VindrImages(sample, height=280, width=200)
    seen = set()
    for exam in sample.ids():
        for side, view in vindr.PANELS:
            out = images.view(exam, side, view)
            seen.add(images.tags[(exam, side, view)]["photometric"])
            assert out.shape == (280, 200) and out.dtype == np.uint8
            assert out[:, :40].mean() > out[:, -40:].mean() + 20      # tissue at the chest wall, air beyond
            assert out[140, 190] < 10 and out[140, 20] > 60           # air is black, tissue is not
    assert seen == {"MONOCHROME1", "MONOCHROME2"}


def test_reference_boxes_land_on_the_annotated_lesion(sample):
    images = vindr.VindrImages(sample, height=280, width=200)
    n = 0
    for exam in sample.ids():
        for box in images.boxes(exam):
            out = images.view(exam, box.laterality, box.view)
            h, w = out.shape
            patch = out[int(box.y0 * h) + 1:int(box.y1 * h) - 1, int(box.x0 * w) + 1:int(box.x1 * w) - 1]
            ring = out[int(box.y0 * h) - 6:int(box.y0 * h) - 3, int(box.x0 * w):int(box.x1 * w)]
            assert patch.mean() > 180 and ring.mean() < 130           # the bright square, and tissue just above it
            assert 0 < box.x0 < box.x1 < 0.5                          # near the chest wall on either side
            n += 1
    assert n == 3


# ---------------------------------------------------------------- reports

def test_every_exam_has_one_labeled_report_with_only_supported_facts(sample_root, sample):
    saved = reports.read(sample_root)
    assert len(saved) == len(sample.studies) == 3 and all(len(texts) == 1 for texts in saved.values())
    for study in sample.studies:
        text = study.report
        assert text.split("\n")[0] == vindr.REPORT_LABEL and reports.is_labeled(text)
        assert not IDENTIFIER.search(text)
        for word in ("prior", "history", "quadrant", "cm", "mm", "margin", "biopsy", "malignan", "cancer", "benign"):
            assert not re.search(rf"\b{word}", text, flags=re.IGNORECASE), word
    by_density = {s.density["R"]: s.report for s in sample.studies}     # aliases follow the identifiers, not STUDIES
    plain, mass, calc = by_density["B"], by_density["C"], by_density["D"]
    assert plain.count("No localized finding is annotated in VinDr-Mammo.") == 2 and "Recorded age" not in plain
    assert "Recorded age 52 years." in mass and "Mass (CC, MLO)" in mass and "Left breast. BI-RADS 4" in mass
    assert "Suspicious Calcification (CC)" in calc and "D (extremely dense)" in calc


def test_reports_are_deterministic(sample_root):
    before = (sample_root / reports.REPORTS_FILE).read_bytes()
    assert reports.write(sample_root) == 3
    assert (sample_root / reports.REPORTS_FILE).read_bytes() == before


# ---------------------------------------------------------------- what is unavailable, and the checks

def test_the_sample_carries_no_outcome_and_no_model_performance(sample):
    assert sample.outcomes_available is False and sample.performance_available is False
    assert not any(hasattr(study, name) for study in sample.studies for name in ("cancer", "outcome", "marks", "hit"))
    lines = [n.line for n in vindr.UNAVAILABLE] + [vindr.BANNER.line]
    assert all("unavailable" in n.line for n in vindr.UNAVAILABLE)
    assert all(len(line.split()) <= 9 and not re.search(r"\d", line) for line in lines)


def test_check_passes_and_prints_counts_only(sample_root, sample):
    lines, ok = vindr.check(sample_root, expect=3)
    assert ok, lines
    text = "\n".join(lines)
    assert "exams with the four standard views: 3 of 3" in text and "exams with exactly one saved report: 3 of 3" in text
    assert "boxes over breast tissue after the transform: 3 of 3" in text and "unavailable, as they must be" in text
    assert not IDENTIFIER.search(text) and not IDENTIFIER.search(" ".join(sample.ids()))


def test_check_fails_without_naming_an_exam(tmp_path):
    root = build_sample(tmp_path / "broken", STUDIES[:2])
    (root / reports.REPORTS_FILE).write_text("")                       # reports missing
    lines, ok = vindr.check(root, expect=2)
    assert not ok and any(line.startswith("FAIL exams with exactly one saved report: 0 of 2") for line in lines)
    rows = (root / "breast-level_annotations.csv").read_text().splitlines()
    (root / "breast-level_annotations.csv").write_text("\n".join(rows[:-1]) + "\n")   # one view missing
    lines, ok = vindr.check(root, expect=2)
    assert not ok and "four standard views" in lines[0] and not IDENTIFIER.search("\n".join(lines))


def test_real_data_patterns_are_ignored_by_git():
    ignored = (ROOT / ".gitignore").read_text().split()
    assert {"real_data/", "*.dicom", "*.dcm", reports.REPORTS_FILE} <= set(ignored)


# ---------------------------------------------------------------- the app

def _html(at) -> str:
    return "\n".join(h.proto.body for h in at.get("html"))


def test_reference_boxes_are_squares_in_their_own_color():
    sys.path[:0] = [p for p in (str(ROOT / "app"),) if p not in sys.path]
    import pandas as pd

    import theme
    import viewer
    box = vindr.ReferenceBox("R", "CC", ("Mass",), "BI-RADS 4", 0.2, 0.3, 0.4, 0.5)
    uris = {panel: "data:image/jpeg;base64," for panel in vindr.PANELS}
    fig = viewer.exam_figure(uris, pd.DataFrame(), {}, False, False, None, image_label=vindr.IMAGE_LABEL,
                             reference=[box])
    shapes = fig.layout.shapes
    assert len(shapes) == 1 and shapes[0].type == "rect" and shapes[0].line.color == theme.REFERENCE
    assert theme.REFERENCE not in set(theme.MODEL_COLORS.values()) | {theme.GOLD}
    assert shapes[0].x0 == pytest.approx(0.6) and shapes[0].x1 == pytest.approx(0.8)      # mirrored for the right breast
    labels = [a.text for a in fig.layout.annotations]
    assert vindr.IMAGE_LABEL in labels and "SYNTHETIC IMAGE" not in labels and "Mass" in labels
    assert "Not model output" in fig.data[0].hovertext[0]


@needs_cohort
def test_synthetic_mode_stays_the_default_when_a_sample_is_configured(sample_root, monkeypatch):
    monkeypatch.setenv(vindr.ENV_ROOT, str(sample_root))
    monkeypatch.delenv("POLARE_DATA_SOURCE", raising=False)
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, at.exception
    assert next(r for r in at.radio if r.label == "Data source").value == "synthetic"
    assert any(t.label == "AI outputs" for t in at.toggle) and vindr.REPORT_LABEL not in _html(at)


@needs_cohort
def test_no_switch_is_offered_without_a_sample(tmp_path, monkeypatch):
    monkeypatch.setenv(vindr.ENV_ROOT, str(tmp_path / "nothing-here"))
    monkeypatch.setenv("POLARE_DATA_SOURCE", "vindr")
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, at.exception
    assert not any(r.label == "Data source" for r in at.radio) and any(t.label == "AI outputs" for t in at.toggle)


@needs_cohort
def test_reading_room_shows_the_sample_with_its_report_and_what_is_unavailable(sample_root, sample, monkeypatch):
    monkeypatch.setenv(vindr.ENV_ROOT, str(sample_root))
    monkeypatch.delenv("POLARE_DATA_SOURCE", raising=False)
    at = AppTest.from_file(APP, default_timeout=180).run()
    next(r for r in at.radio if r.label == "Data source").set_value("vindr").run()
    assert not at.exception, at.exception
    page = _html(at)
    assert page.count(vindr.REPORT_LABEL) >= 2                       # the chip, and the first line of the text
    assert all(theme_line in page for theme_line in (n.line for n in vindr.UNAVAILABLE))
    assert page.count(">Unavailable<") >= 2 and vindr.NO_MARKS in page and "rules only" in page
    assert not IDENTIFIER.search(page)
    assert not any(t.label in ("AI outputs", "Polare check") for t in at.toggle)
    assert not any(b.label == "See similar cases" for b in at.button)
    assert next(t for t in at.toggle if t.label.startswith("LLM wording")).disabled

    with_mass = next(s.exam_id for s in sample.studies if s.boxes and s.age == 52)
    next(s for s in at.selectbox if s.label == "Exam").set_value(with_mass).run()
    next(t for t in at.toggle if t.label == "VinDr-Mammo annotations").set_value(True).run()
    assert not at.exception, at.exception
    page = _html(at)
    assert "reference annotation" in page and "Mass (CC, MLO)" in page and "Recorded age 52 years." in page


@needs_cohort
@pytest.mark.parametrize("module, expected", [
    ("data_curation", ["Unavailable", vindr.REPORT_LABEL, "Follow one exam", "None: no model was run"]),
    ("model_profiles", [vindr.BANNER.line]), ("parameters", [vindr.BANNER.line]), ("evidence", [vindr.BANNER.line]),
])
def test_other_pages_in_vindr_mode(module, expected, sample_root, monkeypatch):
    monkeypatch.setenv(vindr.ENV_ROOT, str(sample_root))
    monkeypatch.setenv("POLARE_DATA_SOURCE", "vindr")
    at = AppTest.from_string(PAGE.format(root=str(ROOT), module=module), default_timeout=180).run()
    assert not at.exception, at.exception
    page = _html(at)
    assert all(text in page for text in expected) and not IDENTIFIER.search(page)
    if module == "data_curation":
        assert "12-month outcome known" not in page and "Stored AI marks (" not in page
