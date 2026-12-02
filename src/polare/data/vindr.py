"""Local VinDr-Mammo sample: an opt-in, read-only source of real mammograms.

VinDr-Mammo v1.0.0 (https://physionet.org/content/vindr-mammo/1.0.0/) is released under a
restricted data license. A small sample can sit on one machine, outside git, and be shown in the
Reading room and Data curation pages next to the synthetic cohort. This module is the only code
that touches it.

What the dataset has: four-view full-field digital mammograms, a density and a BI-RADS category
per breast from the dataset's readers, and boxed findings with a label. What it does not have:
pathology, later exams, a 12-month outcome, or any model output. So a study here never becomes a
ledger row, never feeds a model profile, and its recorded BI-RADS is never read as an outcome.
`VindrSample.outcomes_available` and `.performance_available` are always False.

Rules for this data
- It stays on this machine: no rows, identifiers, pixels or report text in git, logs, screenshots,
  prompts or any external service. Rules mode only.
- Studies are shown under an alias ("VinDr 01"). The dataset's identifiers are used to find files
  and are never displayed or printed.
- `check()` and the command line print counts only.

Sample folder (POLARE_VINDR_ROOT, default real_data/vindr-mammo):
  breast-level_annotations.csv  finding_annotations.csv  metadata.csv
  images/<study>/<image>.dicom  synthetic_reports.jsonl (written by vindr_reports.py)

Run: python -m polare.data.vindr check <sample folder>      (or: make vindr-check)
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from polare.contracts import WhyRow
from polare.data import vindr_reports as reports

ENV_ROOT = "POLARE_VINDR_ROOT"
DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "real_data" / "vindr-mammo"
SOURCE = reports.SOURCE
REPORT_LABEL = reports.REPORT_LABEL
TABLES = ("breast-level_annotations.csv", "finding_annotations.csv", "metadata.csv")
PANELS = [("R", "CC"), ("L", "CC"), ("R", "MLO"), ("L", "MLO")]
HEIGHT, WIDTH = 1000, 800      # 5:4 like the synthetic panels, at twice the resolution
TISSUE_LEVEL = 0.05            # after windowing, anything brighter than this counts as breast
IMAGE_LABEL = "VINDR-MAMMO V1.0.0 · LOCAL SAMPLE"


class SampleError(Exception):
    """Something is wrong with the local sample. The message never contains an identifier."""


# ---------------------------------------------------------------- what the app says about this source

@dataclass(frozen=True)
class Notice:
    title: str
    line: str                    # one plain sentence, at most nine words
    why: tuple[WhyRow, ...]


UNAVAILABLE = (
    Notice("12-month follow-up", "Follow-up and pathology are unavailable for this dataset.", (
        WhyRow(label="Source", text=f"{SOURCE} has reader annotations only: no pathology, no later exam and no "
                                    "12-month outcome."),
        WhyRow(label="Recorded BI-RADS", text="A reader's assessment, shown as recorded. It is not a verified "
                                              "outcome and is never counted as one."),
    )),
    Notice("Model performance", "Model performance is unavailable for these exams.", (
        WhyRow(label="AI marks", text="No model has been run on this sample. Any mark shown on these images is "
                                      "simulated and labeled so."),
        WhyRow(label="Scoring", text="With no outcome, no mark could be scored. Agreement with a reference box is "
                                     "not sensitivity or predictive value."),
        WhyRow(label="Synthetic cohort", text="Model profiles and similar past cases are built from the synthetic "
                                              "cohort only. Open the app without POLARE_DATA_SOURCE=vindr to "
                                              "see them."),
    )),
)
BANNER = Notice("", "This page shows the synthetic cohort only.", (
    WhyRow(label="VinDr-Mammo sample", text="It has no outcomes and no model output, so it adds nothing to a "
                                            "profile, a parameter or a count on this page."),
))
FOOTER = (f"{SOURCE} local sample, used under its restricted data license. Reports are synthetic, derived from the "
          "dataset's annotations. Decision support only: Polare never states a diagnosis or a BI-RADS assessment.")
CURATION_SUB = ("A local sample with images and reader annotations. The report is derived from those annotations. "
                "There is no pathology and no follow-up, so nothing here enters the ledger or a model profile.")
NO_REPORT = "No synthetic report is saved for this exam. Run `make vindr-reports` to write it."
ANNOTATION_HELP = ("Boxes drawn by the dataset's readers, with their label. They are reference annotations, not "
                   "model output, and say nothing about what a model would mark.")
NOT_RECORDED = "not recorded in VinDr-Mammo"


def flow(counts: dict) -> list[tuple[str, str, str]]:
    """The five curation steps for this source: what exists, and what is unavailable."""
    return [
        ("1 · Images", f"{counts['views']} views", f"{counts['studies']} exams, four standard views each, read from "
                                                   "local DICOM files."),
        ("2 · Reader annotations", f"{counts['boxes']} boxes", "Density and BI-RADS per breast and boxed findings, as "
                                                               "recorded by the dataset's readers."),
        ("3 · Report derived", f"{counts['reports']} reports", "One synthetic report per exam, written only from "
                                                               "those annotations."),
        ("4 · Pathology and follow-up", "Unavailable", "The dataset has no pathology and no later exam, so there is "
                                                       "no 12-month outcome."),
        ("5 · Model performance", "Unavailable", "No model has been run on these exams and no mark can be scored."),
    ]


# ---------------------------------------------------------------- the sample

@dataclass(frozen=True)
class SourceView:
    laterality: str
    view: str
    height: int
    width: int
    path: Path = field(repr=False)


@dataclass(frozen=True)
class SourceBox:
    """A boxed finding in source pixels, as recorded by the dataset's readers."""
    laterality: str
    view: str
    labels: tuple[str, ...]
    birads: str | None
    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass(frozen=True)
class ReferenceBox:
    """The same box in the canonical view frame (x from the chest wall, y from the top, both 0-1)."""
    laterality: str
    view: str
    labels: tuple[str, ...]
    birads: str | None
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass
class Study:
    exam_id: str                                  # alias shown in the app, e.g. "VinDr 01"
    views: dict[tuple[str, str], SourceView]
    density: dict[str, str]                       # per side, as recorded: "C", or "" if absent
    birads: dict[str, str]                        # per side, as recorded by the dataset's readers
    boxes: list[SourceBox]
    age: int | None
    report: str | None = field(default=None, repr=False)   # the saved synthetic report, if exactly one exists
    reports_saved: int = 0                        # (kept out of repr so it cannot end up in a log)

    def annotations(self, side: str) -> list[tuple[str, list[str]]]:
        """Finding labels on one side with the views they were boxed on. No claim that boxes match."""
        by_label: dict[str, set[str]] = {}
        for box in self.boxes:
            if box.laterality == side:
                for label in box.labels:
                    by_label.setdefault(label, set()).add(box.view)
        return [(label, sorted(views)) for label, views in sorted(by_label.items())]


@dataclass
class VindrSample:
    root: Path
    studies: list[Study]
    outcomes_available: bool = False      # no pathology, no later exam, no 12-month outcome in this dataset
    performance_available: bool = False   # no model has been run on these exams

    def ids(self) -> list[str]:
        return [s.exam_id for s in self.studies]

    def study(self, exam_id: str) -> Study:
        for s in self.studies:
            if s.exam_id == exam_id:
                return s
        raise KeyError("Unknown exam in the VinDr-Mammo sample")

    def counts(self) -> dict:
        return {"studies": len(self.studies), "views": sum(len(s.views) for s in self.studies),
                "boxes": sum(len(s.boxes) for s in self.studies),
                "reports": sum(s.report is not None for s in self.studies)}


def sample_root() -> Path:
    return Path(os.environ.get(ENV_ROOT) or DEFAULT_ROOT).expanduser()


def available(root: Path | str | None = None) -> bool:
    root = Path(root) if root else sample_root()
    return all((root / name).is_file() for name in TABLES) and (root / "images").is_dir()


def _one(values: list[str]) -> str:
    return ", ".join(values)


def load_sample(root: Path | str | None = None) -> VindrSample:
    """Read the annotation tables and the saved reports. Pixels are read later, one view at a time."""
    root = Path(root) if root else sample_root()
    if not available(root):
        raise SampleError("The VinDr-Mammo sample folder is missing a table or its images folder.")
    breast = reports.grouped_rows(root / TABLES[0], "study_id")
    findings = reports.grouped_rows(root / TABLES[1], "study_id")
    metadata = reports.grouped_rows(root / TABLES[2], "SOP Instance UID")
    saved = reports.read(root)

    studies, incomplete = [], 0
    for number, (study_id, rows) in enumerate(sorted(breast.items()), start=1):
        keys = {(r["laterality"], r["view_position"]) for r in rows}
        if len(rows) != 4 or keys != reports.VIEWS:
            incomplete += 1
            continue
        views = {(r["laterality"], r["view_position"]): SourceView(
            r["laterality"], r["view_position"], int(r["height"]), int(r["width"]),
            root / "images" / study_id / f"{r['image_id']}.dicom") for r in rows}
        density, birads = {}, {}
        for side in reports.SIDES:
            side_rows = [r for r in rows if r["laterality"] == side]
            density[side] = _one(reports.recorded_values(side_rows, "breast_density", r"(?:DENSITY\s+)?([A-D])"))
            birads[side] = _one(reports.recorded_values(side_rows, "breast_birads", r"(?:BI-RADS\s+)?([1-5])"))
        boxes = [SourceBox(r["laterality"], r["view_position"], tuple(reports.finding_labels(r)),
                           r["finding_birads"].strip() or None,
                           *(float(r[c]) for c in reports.COORDINATES))
                 for r in findings.get(study_id, ()) if reports.has_box(r) and reports.finding_labels(r)]
        meta_rows = [m for r in rows for m in metadata.get(r["image_id"], ())]
        ages = reports.recorded_values(meta_rows, "Patient's Age", r"(\d{1,3})\s*Y?")
        age = int(ages[0]) if len(ages) == 1 and 0 < int(ages[0]) <= 89 else None
        texts = saved.get(study_id, [])
        studies.append(Study(exam_id=f"VinDr {number:02d}", views=views, density=density, birads=birads,
                             boxes=boxes, age=age, report=texts[0] if len(texts) == 1 else None,
                             reports_saved=len(texts)))
    if incomplete:
        raise SampleError(f"{incomplete} exam(s) in the VinDr-Mammo sample do not have the four standard views.")
    return VindrSample(root=root, studies=studies)


def study_context(study: Study) -> tuple[dict[str, str], dict[str, str]]:
    """What is known about a sample exam before it is read, in the ledger's own vocabulary, and where
    each value comes from. Only what the dataset records: density and age. Priors, history, implants,
    surgery and the scanner are not in the dataset, so they are left out and read as unknown."""
    from polare.data import parameters as P
    attributes, provenance = {}, {}
    sides = {value for value in study.density.values() if value}
    if len(sides) == 1 and next(iter(sides)) in P.VALUE_ORDER["density"]:
        density = next(iter(sides))
        attributes["density"] = density
        attributes["density_group"] = P.DENSE if density in ("C", "D") else P.NON_DENSE
        provenance["density"] = provenance["density_group"] = "recorded by the dataset's readers"
    if study.age is not None:
        attributes["age_band"] = P.band(study.age, P.AGE_BANDS)
        provenance["age_band"] = "image metadata"
    return attributes, provenance


# ---------------------------------------------------------------- pixels and geometry

@dataclass(frozen=True)
class ViewTransform:
    """How a source image becomes a canonical panel: mirror, crop, scale, pad. Boxes follow the same steps."""
    src_h: int
    src_w: int
    flip: bool                              # mirrored left-right so the chest wall is on the left
    crop: tuple[int, int, int, int]         # x0, y0, x1, y1 in source pixels, after the mirror
    scale: float
    off_x: float                            # padding in output pixels
    off_y: float
    out_h: int
    out_w: int

    def point(self, x: float, y: float) -> tuple[float, float]:
        if self.flip:
            x = self.src_w - x
        return (((x - self.crop[0]) * self.scale + self.off_x) / self.out_w,
                ((y - self.crop[1]) * self.scale + self.off_y) / self.out_h)

    def box(self, xmin: float, ymin: float, xmax: float, ymax: float) -> tuple[float, float, float, float]:
        (xa, ya), (xb, yb) = self.point(xmin, ymin), self.point(xmax, ymax)
        return min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb)


def read_dicom(path: Path) -> tuple[np.ndarray, dict]:
    """One image as float32 in 0-1 where brighter means denser, plus the tags the checks need.

    The stored window (or VOI lookup table) is applied first. MONOCHROME1 stores dense tissue as
    low values, so it is inverted afterwards: every image comes out in the MONOCHROME2 sense.
    """
    try:
        import pydicom
    except ImportError as error:
        raise SampleError("Reading the VinDr-Mammo images needs pydicom: pip install -e '.[vindr]'") from error
    try:
        from pydicom.pixels import apply_voi_lut
    except ImportError:   # pydicom 2
        from pydicom.pixel_data_handlers.util import apply_voi_lut
    ds = pydicom.dcmread(path)
    arr = np.asarray(apply_voi_lut(ds.pixel_array, ds), dtype=np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    arr = (arr - lo) / (hi - lo) if hi > lo else np.zeros_like(arr)
    photometric = str(ds.get("PhotometricInterpretation", "MONOCHROME2")).upper()
    if photometric == "MONOCHROME1":
        arr = 1.0 - arr
    tags = {"rows": int(ds.Rows), "columns": int(ds.Columns), "photometric": photometric,
            "laterality": str(ds.get("ImageLaterality", "")), "view": str(ds.get("ViewPosition", ""))}
    return arr, tags


@dataclass(frozen=True)
class Extent:
    """Where the breast is in one source image, once the chest wall is on the left."""
    h: int
    w: int
    flip: bool      # the image has to be mirrored to put the chest wall on the left
    x1: int         # tissue spans columns 0 .. x1
    y0: int         # and rows y0 .. y1
    y1: int


def _breast_grid(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Tissue connected to the chest-wall edge, on a coarse grid. View markers and stray specks sit
    in the air, away from the chest wall, so they drop out and cannot stretch the crop."""
    h, w = mask.shape
    step = max(1, max(h, w) // 160)
    gh, gw = max(h // step, 1), max(w // step, 1)
    grid = mask[:gh * step, :gw * step].reshape(gh, step, gw, step).mean(axis=(1, 3)) > 0.5
    seen = np.zeros_like(grid)
    seen[:, 0] = grid[:, 0]
    while True:
        grown = seen.copy()
        grown[1:, :] |= seen[:-1, :]
        grown[:-1, :] |= seen[1:, :]
        grown[:, 1:] |= seen[:, :-1]
        grown[:, :-1] |= seen[:, 1:]
        grown &= grid
        if (grown == seen).all():
            return seen, step
        seen = grown


def tissue_extent(arr: np.ndarray) -> Extent:
    """Find the breast. The chest wall is the side of the image that holds the tissue."""
    h, w = arr.shape
    mask = arr > TISSUE_LEVEL
    third = max(w // 3, 1)
    flip = bool(mask[:, -third:].sum() > mask[:, :third].sum())
    grid, step = _breast_grid(mask[:, ::-1] if flip else mask)
    cols, rows = np.flatnonzero(grid.any(axis=0)), np.flatnonzero(grid.any(axis=1))
    if not len(cols) or not len(rows):
        return Extent(h, w, flip, w, 0, h)
    return Extent(h, w, flip, min(w, (int(cols[-1]) + 1) * step), int(rows[0]) * step,
                  min(h, (int(rows[-1]) + 1) * step))


def fit(own: Extent, partner: Extent | None = None, out_h: int = HEIGHT, out_w: int = WIDTH,
        crop: bool = True) -> ViewTransform:
    """Mirror, crop and scale for one image.

    With `crop`, the air beyond the skin line and the empty rows above and below the breast are
    removed. `partner` is the same projection of the other breast: both get one crop size, so the
    right and left views keep the same scale and line up when they hang back to back.
    """
    if crop:
        both = [own] + ([partner] if partner else [])
        pad_x, pad_y = int(0.02 * max(e.w for e in both)), int(0.02 * max(e.h for e in both))
        box = (0, max(0, min(e.y0 for e in both) - pad_y),
               min(max(e.w for e in both), max(e.x1 for e in both) + pad_x),
               min(max(e.h for e in both), max(e.y1 for e in both) + pad_y))
    else:
        box = (0, 0, own.w, own.h)
    crop_w, crop_h = box[2] - box[0], box[3] - box[1]
    scale = min(out_w / crop_w, out_h / crop_h)
    return ViewTransform(src_h=own.h, src_w=own.w, flip=own.flip, crop=box, scale=scale, off_x=0.0,
                         off_y=(out_h - crop_h * scale) / 2, out_h=out_h, out_w=out_w)


def plan_transform(arr: np.ndarray, out_h: int = HEIGHT, out_w: int = WIDTH, crop: bool = True) -> ViewTransform:
    """The transform for a single image on its own (no partner view to match)."""
    return fit(tissue_extent(arr), None, out_h, out_w, crop)


def apply_transform(arr: np.ndarray, t: ViewTransform) -> np.ndarray:
    """The image in the canonical frame as uint8: chest wall on the left edge, black padding elsewhere.
    The crop box may reach past the image (a partner view can be wider); that part stays black."""
    from PIL import Image
    src = arr[:, ::-1] if t.flip else arr
    x0, y0, x1, y1 = t.crop
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x1, t.src_w), min(y1, t.src_h)
    out = np.zeros((t.out_h, t.out_w), dtype=np.uint8)
    ox, oy = round((ix0 - x0) * t.scale + t.off_x), round((iy0 - y0) * t.scale + t.off_y)
    new_w = min(t.out_w - ox, round((ix1 - ix0) * t.scale))
    new_h = min(t.out_h - oy, round((iy1 - iy0) * t.scale))
    if ix1 <= ix0 or iy1 <= iy0 or new_w < 1 or new_h < 1:
        return out
    part = Image.fromarray((np.clip(src[iy0:iy1, ix0:ix1], 0, 1) * 255).astype(np.uint8))
    out[oy:oy + new_h, ox:ox + new_w] = np.asarray(part.resize((new_w, new_h), Image.LANCZOS))
    return out


class VindrImages:
    """ImageProvider for the local sample. Views come back in the canonical frame, like the synthetic ones.

    Each view is cropped to the breast together with the same projection of the other side, so a
    right and left pair share one scale. Decoded pixels are held only for the pair being prepared.
    """

    def __init__(self, sample: VindrSample, height: int = HEIGHT, width: int = WIDTH, crop: bool = True):
        self.sample, self.height, self.width, self.crop = sample, height, width, crop
        self._transforms: dict[tuple[str, str, str], ViewTransform] = {}
        self._extents: dict[tuple[str, str, str], Extent] = {}
        self._arrays: dict[tuple[str, str, str], np.ndarray] = {}
        self.tags: dict[tuple[str, str, str], dict] = {}

    def _array(self, key: tuple[str, str, str]) -> np.ndarray:
        if key not in self._arrays:
            exam_id, laterality, view = key
            source = self.sample.study(exam_id).views[(laterality, view)]
            if not source.path.is_file():
                raise SampleError("An image file of the VinDr-Mammo sample is missing.")
            arr, self.tags[key] = read_dicom(source.path)
            while len(self._arrays) >= 2:          # keep one projection pair in memory, no more
                self._arrays.pop(next(iter(self._arrays)))
            self._arrays[key] = arr
            self._extents[key] = tissue_extent(arr)
        return self._arrays[key]

    def _extent(self, key: tuple[str, str, str]) -> Extent:
        if key not in self._extents:
            self._array(key)
        return self._extents[key]

    def transform(self, exam_id: str, laterality: str, view: str) -> ViewTransform:
        key = (exam_id, laterality, view)
        if key not in self._transforms:
            other = (exam_id, "L" if laterality == "R" else "R", view)
            own, partner = self._extent(key), self._extent(other)
            self._transforms[key] = fit(own, partner, self.height, self.width, self.crop)
            self._transforms[other] = fit(partner, own, self.height, self.width, self.crop)
        return self._transforms[key]

    def view(self, exam_id: str, laterality: str, view: str) -> np.ndarray:
        t = self.transform(exam_id, laterality, view)
        return apply_transform(self._array((exam_id, laterality, view)), t)

    def boxes(self, exam_id: str) -> list[ReferenceBox]:
        """The study's reference boxes, moved with their image into the canonical frame."""
        out = []
        for b in self.sample.study(exam_id).boxes:
            t = self.transform(exam_id, b.laterality, b.view)
            out.append(ReferenceBox(b.laterality, b.view, b.labels, b.birads, *t.box(b.xmin, b.ymin, b.xmax, b.ymax)))
        return out


# ---------------------------------------------------------------- validation (counts only)

def _raw_findings(root: Path) -> tuple[int, int]:
    """(finding rows, rows whose side and view equal those of the image they point to)."""
    with (root / TABLES[0]).open(newline="", encoding="utf-8-sig") as file:
        image = {r["image_id"]: (r["laterality"], r["view_position"]) for r in csv.DictReader(file)}
    with (root / TABLES[1]).open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    return len(rows), sum(image.get(r["image_id"]) == (r["laterality"], r["view_position"]) for r in rows)


def check(root: Path | str | None = None, expect: int | None = 12) -> tuple[list[str], bool]:
    """Validate the local sample. Returns printable lines (counts only, never an identifier) and pass/fail."""
    root = Path(root) if root else sample_root()
    lines, ok = [], True

    def report(label: str, got: int, want: int, extra: str = "") -> None:
        nonlocal ok
        good = got == want
        ok = ok and good
        lines.append(f"{'ok  ' if good else 'FAIL'} {label}: {got} of {want}{extra}")

    try:
        sample = load_sample(root)
    except SampleError as error:
        return [f"FAIL {error}"], False
    n = len(sample.studies)
    report("exams in the sample", n, n if expect is None else expect)
    report("exams with the four standard views", sum(set(s.views) == reports.VIEWS for s in sample.studies), n)

    fresh = list(reports.generate(root).values())      # same order as the studies: sorted by identifier
    report("exams with exactly one saved report", sum(s.reports_saved == 1 for s in sample.studies), n)
    report("reports labeled, with every section", sum(bool(s.report) and reports.is_labeled(s.report)
                                                      for s in sample.studies), n)
    report("saved reports equal to a fresh generation", sum(s.report == text for s, text in
                                                            zip(sample.studies, fresh)), n)
    saved_total = sum(len(texts) for texts in reports.read(root).values())
    report("saved reports that belong to a sample exam", sum(s.reports_saved for s in sample.studies), saved_total)

    images = VindrImages(sample)
    views = decoded = shape = sides = chest = visible = 0
    n_boxes = inside = unit = on_tissue = 0
    photometric: dict[str, int] = {}
    for s in sample.studies:
        panels = {}
        for (lat, view), source in s.views.items():
            views += 1
            try:
                panels[(lat, view)] = images.view(s.exam_id, lat, view)
            except SampleError as error:
                if "pydicom" in str(error):
                    return lines + [f"FAIL {error}"], False
                continue
            except Exception:
                continue
            decoded += 1
            tags, out = images.tags[(s.exam_id, lat, view)], panels[(lat, view)]
            photometric[tags["photometric"]] = photometric.get(tags["photometric"], 0) + 1
            shape += (tags["rows"], tags["columns"]) == (source.height, source.width)
            sides += (tags["laterality"] or lat, tags["view"] or view) == (lat, view)
            tissue = out > TISSUE_LEVEL * 255
            third = out.shape[1] // 3
            chest += bool(tissue[:, :third].sum() > tissue[:, -third:].sum())
            visible += bool(tissue.any() and 0.02 < tissue.mean() < 0.98 and np.median(out[tissue]) > 20)
        for b, ref in zip(s.boxes, images.boxes(s.exam_id) if len(panels) == 4 else []):
            n_boxes += 1
            source = s.views[(b.laterality, b.view)]
            inside += 0 <= b.xmin < b.xmax <= source.width and 0 <= b.ymin < b.ymax <= source.height
            unit += 0 <= ref.x0 < ref.x1 <= 1 and 0 <= ref.y0 < ref.y1 <= 1
            out = panels[(b.laterality, b.view)]
            h, w = out.shape
            patch = out[int(ref.y0 * h):max(int(ref.y1 * h), int(ref.y0 * h) + 1),
                        int(ref.x0 * w):max(int(ref.x1 * w), int(ref.x0 * w) + 1)]
            on_tissue += bool(patch.size and (patch > TISSUE_LEVEL * 255).mean() >= 0.5)
    report("views decoded from DICOM", decoded, views, f" ({', '.join(f'{k} {v}' for k, v in sorted(photometric.items()))})")
    report("image size equal to the annotation table", shape, views)
    report("DICOM side and view equal to the annotation table", sides, views)
    report("chest wall on the left after the transform", chest, views)
    report("breast visible on a dark background", visible, views)
    rows, matching = _raw_findings(root)
    report("finding rows on the side and view of their image", matching, rows)
    total_boxes = sum(len(s.boxes) for s in sample.studies)
    report("boxes checked", n_boxes, total_boxes)
    report("boxes inside their source image", inside, total_boxes)
    report("boxes inside the panel after the transform", unit, total_boxes)
    report("boxes over breast tissue after the transform", on_tissue, total_boxes)
    unavailable = not sample.outcomes_available and not sample.performance_available
    ok = ok and unavailable
    lines.append(f"{'ok  ' if unavailable else 'FAIL'} 12-month outcome, pathology and model performance: "
                 f"{'unavailable, as they must be' if unavailable else 'marked available'}")
    return lines, ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the local VinDr-Mammo sample. Prints counts only.")
    parser.add_argument("command", choices=["check"])
    parser.add_argument("sample", nargs="?", type=Path, default=None, help=f"Sample folder (default: ${ENV_ROOT})")
    parser.add_argument("--expect", type=int, default=12, help="Number of exams the sample should hold")
    args = parser.parse_args()
    lines, ok = check(args.sample, args.expect)
    print("\n".join(lines))
    print("vindr-check OK" if ok else "vindr-check FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
