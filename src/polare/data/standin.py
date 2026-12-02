"""One dataset: synthetic records read on real images.

The synthetic cohort has what the concept needs (reports, pathology, two models' marks, 12-month
outcomes), but its pictures are drawings. The local VinDr-Mammo sample has real mammograms with a
density, an age and boxed findings from the dataset's readers, but no outcome and no model output.
When the sample is on this machine, the reading list becomes one exam per sample exam: the sample
exam's four views, shown with the unread synthetic record that agrees best with what its readers
recorded.

  density   the record's density equals the recorded one whenever such a record exists
  finding   a sample exam with a boxed finding is paired with a record whose 12-month outcome is a
            cancer of that type on that side; a sample exam with no box is paired with a record
            that has no cancer (and no implants, which no sample image shows)
  stories   records that tell one of the guided stories come first, so the reading list covers them

The record's marks and its outcome marker were placed on a drawing. `Placement` moves them onto the
real view: a point on the record's cancer goes onto the readers' box, any other point goes to the
same relative place inside the real breast, and a mark is shrunk until it fits inside the skin line.

Past cases (the similar-cases gallery) are synthetic exams too, and there are far more of them than
sample exams. `StandIns.lend` gives each example in one gallery a single real view: a view with a
readers' box of the same type for an example whose breast had a cancer, a view with no box otherwise,
spread so that no picture is shown twice while another is free: with few boxed views in a sample,
only the first cancer of a type gets the box and the next ones go on a view with none. A view may be
lent to an example of the other side, which is why a lent view is first cleared of everything outside
the breast.

What this is and is not. The image is a stand-in: the person in it did not have this report, these
marks or this outcome, and the app says so on the image. The dataset's own annotations are used to
choose and to place, nothing else: a recorded BI-RADS category or a box is never counted as an
outcome, and a paired exam adds nothing to the ledger, a profile or a count. Everything about the
sample stays on this machine (see vindr.py). The history behind every count stays synthetic.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from polare.data import geometry as geo
from polare.data import vindr
from polare.data import vindr_marks as sim

IMAGE_LABEL = "VINDR-MAMMO IMAGE · SYNTHETIC RECORD"
THUMB_LABEL = "VINDR-MAMMO STAND-IN"
MARK_NOTE = sim.MARK_NOTE
ABOUT = ("The image is a stand-in from the VinDr-Mammo sample. The report, the AI marks and the outcome belong "
         "to a synthetic record, not to the person in the image.")
FOOTER = (f"Images: {vindr.SOURCE} local sample, shown as stand-ins under its restricted data license. Records, AI "
          "marks and outcomes are synthetic. Decision support only: Polare never states a diagnosis or a BI-RADS "
          "assessment.")
PAST_CASES_NOTE = ("Past exams come from the synthetic history. Each is shown on a VinDr-Mammo image that "
                   "stands in for it.")
DENSITIES = "ABCD"
REACH = 0.14         # panel widths: a point this near the record's cancer moves onto the readers' box
MIN_RADIUS = 0.02    # a mark is never drawn smaller than this


def local(ip: Optional[str]) -> bool:
    """Is the reader's browser on this machine? Streamlit reports no address for localhost. The real
    images are shown to no other reader; the app is also started so that it answers this machine only."""
    return ip in (None, "127.0.0.1", "::1")


# ---------------------------------------------------------------- who borrows whose images

@dataclass(frozen=True)
class Donor:
    """What one sample exam offers, in the record's vocabulary. The alias is the only name it has here."""
    alias: str
    density: str               # "" when the two breasts differ or nothing is recorded
    age: Optional[int]
    boxed: bool                # the readers boxed something
    finding: Optional[str]     # its finding type, when exactly one (type, side) is boxed
    side: Optional[str]


@dataclass(frozen=True)
class Record:
    """What the demo helper knows about one unread synthetic exam (it may look at the answer key)."""
    exam_id: str
    density: str
    age: int
    cancer: Optional[str]      # finding type of the 12-month cancer, if there is one
    side: Optional[str]
    implants: bool
    marks: int


def donors(sample: vindr.VindrSample) -> list[Donor]:
    out = []
    for study in sample.studies:
        densities = {value for value in study.density.values() if value}
        groups = {(kind.value, box.laterality) for box in study.boxes if (kind := sim.box_type(box)) is not None}
        finding, side = next(iter(groups)) if len(groups) == 1 else (None, None)
        out.append(Donor(alias=study.exam_id, density=next(iter(densities)) if len(densities) == 1 else "",
                         age=study.age, boxed=bool(study.boxes), finding=finding, side=side))
    return out


@dataclass(frozen=True)
class Loan:
    """One real view lent to one past-case example."""
    alias: str
    side: str        # whose pixels are shown: the sample exam's own side, which may not be the example's
    boxed: bool      # the view carries a readers' box of the example's cancer type


def _off(a: str, b: str) -> int:
    """How far apart two densities are; 2 when either is not recorded."""
    known = all(len(d) == 1 and d in DENSITIES for d in (a, b))
    return abs(DENSITIES.index(a) - DENSITIES.index(b)) if known else 2


def clean(panel: np.ndarray) -> np.ndarray:
    """The view with everything outside the breast set to black. A burned-in view marker would read
    wrong on a view lent to an example of the other side."""
    solid, step = sim.breast_outline(panel)
    grown = solid.copy()
    for _ in range(2):                                   # keep the skin line itself
        wider = grown.copy()
        wider[1:, :] |= grown[:-1, :]
        wider[:-1, :] |= grown[1:, :]
        wider[:, 1:] |= grown[:, :-1]
        grown = wider
    mask = np.zeros(panel.shape, dtype=bool)
    fine = grown.repeat(step, axis=0).repeat(step, axis=1)[:panel.shape[0], :panel.shape[1]]
    mask[:fine.shape[0], :fine.shape[1]] = fine
    return np.where(mask, panel, 0).astype(panel.dtype)


def _fits(donor: Donor, record: Record) -> bool:
    """A record may borrow a sample exam only where a reader would not see a contradiction."""
    if record.implants:
        return False
    if donor.boxed:
        return donor.finding is not None and (record.cancer, record.side) == (donor.finding, donor.side)
    return record.cancer is None


def _rank(donor: Donor, record: Record) -> tuple:
    """Smaller is better: the recorded density, then a record with marks to read, then the nearest age."""
    return (_off(record.density, donor.density), record.marks == 0,
            abs(record.age - donor.age) if donor.age is not None else 0, record.exam_id)


def pair(sample_exams: list[Donor], records: list[Record],
         stories: Optional[dict[str, list[str]]] = None) -> dict[str, str]:
    """exam_id -> sample alias: one record per sample exam, and no record twice.

    `stories` maps a guided story to the records that tell it, best first. Each story takes a sample
    exam first; the sample exams that are left take the record that fits them best. A sample exam that
    no record fits stays out of the reading list."""
    free = {d.alias: d for d in sample_exams}
    left = {r.exam_id: r for r in records}
    pairs: dict[str, str] = {}

    def take(donor: Donor, record: Record) -> None:
        pairs[record.exam_id] = donor.alias
        free.pop(donor.alias)
        left.pop(record.exam_id)

    for exam_ids in (stories or {}).values():
        best = None
        for record in (left[e] for e in exam_ids if e in left):
            fitting = sorted((d for d in free.values() if _fits(d, record)), key=lambda d: (_rank(d, record), d.alias))
            if fitting and _rank(fitting[0], record)[0] == 0:      # same density: take it
                best = (fitting[0], record)
                break
            best = best or ((fitting[0], record) if fitting else None)
        if best:
            take(*best)
    for donor in sorted(free.values(), key=lambda d: d.alias):
        fitting = sorted((r for r in left.values() if _fits(donor, r)), key=lambda r: _rank(donor, r))
        if fitting:
            take(donor, fitting[0])
    return pairs


# ---------------------------------------------------------------- from the drawing onto the real view

def _gap(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Distance between two points in panel widths."""
    return math.hypot(a[0] - b[0], (a[1] - b[1]) * sim.ASPECT)


def _drawn_rows(view: str) -> tuple[float, float]:
    """First and last height at which the drawing has breast tissue."""
    ys = np.linspace(0, 1, 401)
    inside = ys[geo.skin_line(view, ys) > geo.pectoral_line(view, ys) + 0.05]
    return float(inside[0]), float(inside[-1])


class Placement:
    """Moves a point of one drawn view onto the real view that stands in for it.

    `anchors` are (x, y, box): the record's cancer on the drawing and the readers' box it lands on."""

    def __init__(self, panel: np.ndarray, view: str, anchors: tuple = ()):
        self.breast, self.step = sim.breast_outline(panel)
        self.shape, self.view, self.anchors = panel.shape, view, tuple(anchors)
        rows = np.flatnonzero(self.breast.any(axis=1))
        h = panel.shape[0]
        self.top, self.bottom = (rows[0] * self.step / h, (rows[-1] + 1) * self.step / h) if len(rows) else (0.0, 1.0)
        self.drawn_top, self.drawn_bottom = _drawn_rows(view)
        cells = np.argwhere(self.breast)
        self.middle = ((cells[:, 1].mean() + 0.5) * self.step / panel.shape[1],
                       (cells[:, 0].mean() + 0.5) * self.step / h) if len(cells) else (0.3, 0.5)

    def _skin(self, y: float) -> float:
        """How far the real breast reaches from the chest wall at height y, in panel widths."""
        row = min(int(y * self.shape[0]) // self.step, self.breast.shape[0] - 1)
        cells = np.flatnonzero(self.breast[row])
        return (cells[-1] + 1) * self.step / self.shape[1] if len(cells) else 0.0

    def point(self, x: float, y: float) -> tuple[float, float]:
        """A point on the record's cancer goes onto the readers' box; any other keeps its relative
        height in the breast and its depth between the chest wall and the skin."""
        for sx, sy, box in self.anchors:
            if _gap((x, y), (sx, sy)) <= REACH:
                cx, cy = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
                return (float(np.clip(cx + x - sx, box.x0, box.x1)), float(np.clip(cy + y - sy, box.y0, box.y1)))
        share = float(np.clip((y - self.drawn_top) / (self.drawn_bottom - self.drawn_top), 0, 1))
        y2 = self.top + (0.06 + 0.88 * share) * (self.bottom - self.top)
        skin, muscle = float(geo.skin_line(self.view, y)), float(geo.pectoral_line(self.view, y))
        muscle_share = min(muscle / skin, 0.9) if skin > 0 else 0.0     # keep clear of the pectoral muscle on MLO
        depth = geo.depth_fraction(self.view, x, y)
        return self._skin(y2) * (muscle_share + (1 - muscle_share) * (0.08 + 0.80 * depth)), y2

    def mark(self, x: float, y: float, radius: float) -> tuple[float, float, float]:
        """Where a mark goes and how large it may be: it always ends up inside the skin line."""
        x2, y2 = self.point(x, y)
        room = sim._room(self.breast, self.step, self.shape, x2, y2, radius)
        for _ in range(12):                      # too close to the edge: step toward the middle of the breast
            if room >= MIN_RADIUS:
                break
            x2, y2 = x2 + 0.15 * (self.middle[0] - x2), y2 + 0.15 * (self.middle[1] - y2)
            room = sim._room(self.breast, self.step, self.shape, x2, y2, radius)
        return float(x2), float(y2), float(max(room, MIN_RADIUS))

    def on_box(self, box, radius: float) -> tuple[float, float, float]:
        """A mark that was on the cancer: the middle of the readers' box, as large as it fits."""
        x, y = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
        return x, y, float(max(sim._room(self.breast, self.step, self.shape, x, y, radius), MIN_RADIUS))

    def inside(self, x: float, y: float) -> bool:
        row = min(int(y * self.shape[0]) // self.step, self.breast.shape[0] - 1)
        col = min(int(x * self.shape[1]) // self.step, self.breast.shape[1] - 1)
        return bool(0 <= x <= 1 and 0 <= y <= 1 and self.breast[row, col])


class StandIns:
    """The paired reading list: which sample exam each record borrows, its views, and where things go.

    `panel(alias, laterality, view)` returns one real view in the canonical frame; the app passes its
    cached reader so a view is decoded once."""

    def __init__(self, images: vindr.VindrImages, pairs: dict[str, str], truth: dict[str, dict],
                 panel: Optional[Callable[[str, str, str], np.ndarray]] = None):
        self.images, self.pairs, self.truth = images, dict(pairs), truth
        self._panel = panel or images.view
        self._placements: dict[tuple[str, str, str], Placement] = {}

    def has(self, exam_id: str) -> bool:
        return exam_id in self.pairs

    def view(self, exam_id: str, laterality: str, view: str) -> np.ndarray:
        return self._panel(self.pairs[exam_id], laterality, view)

    def _anchors(self, exam_id: str, laterality: str, view: str) -> tuple:
        """The record's cancer on this view and the readers' box of the same type it lands on."""
        scene = self.truth.get(exam_id, {})
        if not scene.get("cancer") or scene.get("laterality") != laterality:
            return ()
        boxes = [b for b in self.images.boxes(self.pairs[exam_id]) if (b.laterality, b.view) == (laterality, view)
                 and (kind := sim.box_type(b)) is not None and kind.value == scene.get("finding_type")]
        return ((*geo.site_xy(scene["site"], view), boxes[0]),) if boxes else ()

    def placement(self, exam_id: str, laterality: str, view: str) -> Placement:
        key = (exam_id, laterality, view)
        if key not in self._placements:
            self._placements[key] = Placement(self.view(exam_id, laterality, view), view,
                                              self._anchors(exam_id, laterality, view))
        return self._placements[key]

    def place_marks(self, exam_id: str, marks: pd.DataFrame) -> pd.DataFrame:
        """The record's marks with x, y and radius moved onto the real views. Nothing else changes."""
        out = marks.copy()
        for i, m in zip(out.index, marks.itertuples()):
            out.loc[i, ["x", "y", "radius"]] = self.placement(exam_id, m.laterality, m.view).mark(m.x, m.y, m.radius)
        return out

    def cancer_points(self, exam_id: str) -> dict[str, tuple[float, float]]:
        """Where the answer key's cancer goes on each view of the affected breast (demo reveal only)."""
        scene = self.truth.get(exam_id, {})
        if not scene.get("cancer"):
            return {}
        return {view: self.placement(exam_id, scene["laterality"], view).point(*geo.site_xy(scene["site"], view))
                for view in ("CC", "MLO")}

    # ---------------- past cases: one lent view per example

    def lend(self, examples: list) -> list[Loan]:
        """A real view for each `CaseExample` of one gallery, in order (see the module docstring)."""
        sample = self.images.sample
        offers = {d.alias: d for d in donors(sample)}
        boxed = {(s.exam_id, b.laterality, b.view): kind.value for s in sample.studies for b in s.boxes
                 if (kind := sim.box_type(b)) is not None}
        plain = [Loan(d.alias, side, False) for d in offers.values() if not d.boxed for side in ("L", "R")]
        used: Counter = Counter()
        loans = []
        for ex in examples:
            side, view = ex.laterality.value, ex.view.value
            fitting = [Loan(alias, s, True) for (alias, s, v), kind in boxed.items()
                       if ex.cancer_x is not None and v == view and kind == ex.cancer_type]
            options = fitting + plain or [Loan(d.alias, s, False) for d in offers.values() for s in ("L", "R")]
            # a picture not yet in this gallery first, then the readers' box, the example's own side, its density
            loan = min(options, key=lambda o: (used[(o.alias, o.side, view)], not o.boxed, o.side != side,
                                               _off(ex.density, offers[o.alias].density), o.alias, o.side))
            used[(loan.alias, loan.side, view)] += 1
            loans.append(loan)
        return loans

    def _lent(self, loan: Loan, view: str) -> Placement:
        key = ("lent", loan.alias, loan.side, view)
        if key not in self._placements:
            self._placements[key] = Placement(self._panel(loan.alias, loan.side, view), view)
        return self._placements[key]

    def example_view(self, loan: Loan, view: str) -> np.ndarray:
        return clean(self._panel(loan.alias, loan.side, view))

    def place_example(self, example, loan: Loan) -> tuple[list, Optional[tuple[float, float]]]:
        """The example's marks and its cancer area on the lent view. A mark that was on the cancer goes
        onto the readers' box when the view has one; the cancer area is drawn where that mark is."""
        view, spot = example.view.value, self._lent(loan, example.view.value)
        box = next((b for b in self.images.boxes(loan.alias) if (b.laterality, b.view) == (loan.side, view)
                    and (kind := sim.box_type(b)) is not None and kind.value == example.cancer_type), None) \
            if loan.boxed else None
        marks, on_cancer = [], None
        for m in example.marks:
            hit = m.mark_id in example.hits
            x, y, r = spot.on_box(box, m.radius) if hit and box is not None else spot.mark(m.x, m.y, m.radius)
            on_cancer = (x, y) if hit and on_cancer is None else on_cancer
            marks.append(m.model_copy(update={"x": x, "y": y, "radius": r}))
        if example.cancer_x is None:
            return marks, None
        if box is not None:
            return marks, ((box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2)
        return marks, on_cancer or spot.point(example.cancer_x, example.cancer_y)


def summary(standins: StandIns, marks: pd.DataFrame) -> list[str]:
    """Counts only, never an identifier: how the pairing came out and whether every mark is inside a breast."""
    placed = inside = on_box = on_cancer = 0
    for exam_id in standins.pairs:
        own = marks[marks.exam_id == exam_id]
        moved = standins.place_marks(exam_id, own)
        for before, after in zip(own.itertuples(), moved.itertuples()):
            spot = standins.placement(exam_id, after.laterality, after.view)
            placed += 1
            inside += spot.inside(after.x, after.y)
            for sx, sy, box in spot.anchors:
                near = _gap((before.x, before.y), (sx, sy)) <= REACH
                on_cancer += near
                on_box += near and box.x0 <= after.x <= box.x1 and box.y0 <= after.y <= box.y1
    anchored = sum(bool(standins._anchors(e, standins.truth.get(e, {}).get("laterality", ""), v))
                   for e in standins.pairs for v in ("CC", "MLO"))
    return [f"exams in the reading list: {len(standins.pairs)}",
            f"sample exams used: {len(set(standins.pairs.values()))}",
            f"records with a cancer: {sum(bool(standins.truth.get(e, {}).get('cancer')) for e in standins.pairs)}",
            f"views where the cancer lands on a readers' box: {anchored}",
            f"marks placed: {placed}, inside the breast: {inside} of {placed}",
            f"marks on the record's cancer: {on_cancer}, of them inside the box: {on_box} of {on_cancer}"]
