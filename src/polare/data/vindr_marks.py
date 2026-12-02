"""Simulated AI output for the local VinDr-Mammo sample. For the demonstration only.

No model has been run on these images, and the dataset has no outcome to judge a mark against.
To show how Polare reads AI marks on a real mammogram, this module draws the marks the two
placeholder models could have left: `model_a` (a region with a finding type) and `model_b`
(a Grad-CAM hot spot with no finding type). They follow the same habits the simulator gives the
models in the synthetic cohort: Model A tends to stay silent on asymmetries and architectural
distortion in dense breasts and leaves extra calcification marks there; Model B tends to stay
silent on calcifications and leaves stray hot spots.

What this is not: model output, a measurement of anything, or evidence about these exams. A mark
placed on a reader's box is not a "hit", a mark elsewhere is not a "false mark", and nothing here
is ever counted. The marks are deterministic for an exam alias, are never written to disk, and
never enter the ledger. Everything the app shows about them is labeled simulated.
"""

from __future__ import annotations

import math
import zlib
from datetime import date

import numpy as np

from polare.contracts import AIMark, AIOutput, FindingType, WhyRow
from polare.data.models import MODELS, version_on
from polare.data.vindr import TISSUE_LEVEL, Notice, ReferenceBox, _breast_grid

FT = FindingType
ASPECT = 1.25   # panel height / width: a radius is given in panel widths, like every AIMark
LABEL_TYPES = {"mass": FT.MASS, "suspicious calcification": FT.CALCIFICATION, "asymmetry": FT.ASYMMETRY,
               "focal asymmetry": FT.ASYMMETRY, "global asymmetry": FT.ASYMMETRY,
               "architectural distortion": FT.ARCHITECTURAL_DISTORTION}
A_RADIUS, B_RADIUS = (0.035, 0.085), (0.09, 0.15)
APART = 0.12    # gap kept around a stray mark: no accidental "agreement", and room for both labels

MARK_NOTE = "Simulated mark, not model output"
NOTICE = Notice("Simulated", "These AI marks are simulated, not model output.", (
    WhyRow(label="The marks", text="Drawn for the demonstration, following the habits of the two placeholder models. "
                                   "No model was run on these images."),
    WhyRow(label="Polare check", text="Each line and count comes from the synthetic cohort's history, matched on the "
                                      "model, the score, whether the other model agrees and this exam's recorded "
                                      "breast density."),
    WhyRow(label="Not claimed", text="This exam has no outcome. No mark here is counted as right or wrong, and a mark "
                                     "on a reader's box is not a measure of performance."),
))
CARD_ROWS = (
    WhyRow(label="This mark", text="Simulated for the demonstration. No model was run on this image."),
    WhyRow(label="History", text="Synthetic cohort only. None of it comes from this exam or from VinDr-Mammo."),
)
PAST_CASES_NOTE = "These past exams are from the synthetic cohort. The exam on screen is not one of them."
OFF_HINT = "No model has been run on this exam. Turn on Simulated AI outputs to see how Polare would read marks here."


def box_type(box: ReferenceBox) -> FindingType | None:
    """The finding type a detector would name for a reference box, if its label is one of the four."""
    return next((LABEL_TYPES[label.casefold()] for label in box.labels if label.casefold() in LABEL_TYPES), None)


def breast_outline(panel: np.ndarray) -> tuple[np.ndarray, int]:
    """The breast as a solid shape on a coarse grid, and the cell size in pixels.

    Fatty tissue can be as dark as air, so the bright-pixel mask has holes. A mark has to stay inside
    the skin line, not inside the bright parts: each row is filled from the chest wall out to the last
    cell that is breast."""
    grid, step = _breast_grid(panel > TISSUE_LEVEL * 255)
    solid = np.zeros_like(grid)
    for row in np.flatnonzero(grid.any(axis=1)):
        solid[row, :np.flatnonzero(grid[row])[-1] + 1] = True
    return solid, step


def _erode(grid: np.ndarray) -> np.ndarray:
    """One step inward, with all eight neighbours: what is left is at least one cell from the outside."""
    rows = grid.copy()
    rows[1:, :] &= grid[:-1, :]
    rows[:-1, :] &= grid[1:, :]
    out = rows.copy()
    out[:, 1:] &= rows[:, :-1]
    out[:, :-1] &= rows[:, 1:]
    out[0, :] = out[-1, :] = out[:, 0] = out[:, -1] = False   # every panel edge is outside, the chest wall too:
    return out                                                # a ring across it would land on the other breast


def _inside(breast: np.ndarray, step: int, width: int, radius: float) -> np.ndarray:
    """Places on the coarse grid where a mark of this radius sits wholly inside the breast."""
    for _ in range(math.ceil(radius * width / step)):
        breast = _erode(breast)
    return breast


def _room(breast: np.ndarray, step: int, shape: tuple[int, int], x: float, y: float, limit: float) -> float:
    """How large a circle fits inside the breast around a point, in panel widths (at most `limit`)."""
    h, w = shape
    row, col = min(int(y * h) // step, breast.shape[0] - 1), min(int(x * w) // step, breast.shape[1] - 1)
    steps = 0
    while breast[row, col] and steps * step / w < limit:
        breast, steps = _erode(breast), steps + 1
    return min(limit, max(steps - 1, 0) * step / w)


def _gap(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Distance between two points in panel widths."""
    return math.hypot(a[0] - b[0], (a[1] - b[1]) * ASPECT)


def _stray(rng, breast: np.ndarray, step: int, shape: tuple[int, int], radius: float, boxes: list[ReferenceBox],
           taken: list[tuple[float, float, float]]) -> tuple[float, float] | None:
    """A place inside the breast, away from every reference box and from the marks already there."""
    h, w = shape
    grid = _inside(breast, step, w, radius)
    cells = np.argwhere(grid)
    rng.shuffle(cells)
    for row, col in cells[:400]:
        x, y = (col + 0.5) * step / w, (row + 0.5) * step / h
        off_box = all(not (b.x0 - radius <= x <= b.x1 + radius and b.y0 - radius / ASPECT <= y <= b.y1 + radius / ASPECT)
                      for b in boxes)
        if off_box and all(_gap((x, y), (tx, ty)) > radius + tr + APART for tx, ty, tr in taken):
            return float(x), float(y)
    return None


def simulate(exam_id: str, panels: dict[tuple[str, str], np.ndarray], boxes: list[ReferenceBox], density: str,
             as_of: date) -> list[AIOutput]:
    """The simulated inference log for one sample exam: one `AIOutput` per placeholder model.

    `panels` are the four views in the canonical frame (uint8), `boxes` the dataset's reference boxes
    in the same frame, `density` the recorded category. The same alias always gives the same marks.
    """
    rng = np.random.default_rng(zlib.crc32(f"polare-simulated|{exam_id}".encode()))
    dense = density in ("C", "D")
    marks: dict[str, list[AIMark]] = {"model_a": [], "model_b": []}
    breast = {key: breast_outline(panel) for key, panel in panels.items()}   # (solid shape, cell size)
    taken: dict[tuple[str, str], list[tuple[float, float, float]]] = {key: [] for key in panels}

    def add(model_id: str, laterality: str, view: str, x: float, y: float, radius: float, score: float,
            finding_type: FindingType) -> None:
        number = len(marks[model_id]) + 1
        marks[model_id].append(AIMark(mark_id=f"sim-{model_id[-1]}{number}", laterality=laterality, view=view,
                                      x=float(np.clip(x, 0, 1)), y=float(np.clip(y, 0, 1)), radius=round(radius, 3),
                                      score=round(float(score), 1), finding_type=finding_type))
        taken[(laterality, view)].append((x, y, radius))

    for box in boxes:   # what each model leaves on a finding the readers boxed
        kind = box_type(box)
        if kind is None or (box.laterality, box.view) not in panels:
            continue
        key = (box.laterality, box.view)
        cx, cy = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
        size = max(box.x1 - box.x0, (box.y1 - box.y0) * ASPECT) / 2

        def fitted(x: float, y: float, wanted: float, smallest: float, key=key) -> float:
            """The wanted radius, shrunk if needed so the mark does not spill past the skin line."""
            return max(smallest, min(wanted, _room(*breast[key], panels[key].shape, x, y, wanted)))

        quiet_a = kind in (FT.ASYMMETRY, FT.ARCHITECTURAL_DISTORTION) and dense
        if not quiet_a:
            score = rng.uniform(72, 94) if kind == FT.MASS else rng.uniform(46, 88)
            add("model_a", *key, cx, cy, fitted(cx, cy, float(np.clip(size * 1.15, *A_RADIUS)), 0.03), score, kind)
        if kind != FT.CALCIFICATION:
            bx, by = cx + rng.uniform(-0.015, 0.015), cy + rng.uniform(-0.015, 0.015)
            add("model_b", *key, bx, by, fitted(bx, by, float(np.clip(size * 1.7, *B_RADIUS)), 0.06),
                rng.uniform(58, 92), FT.UNKNOWN)

    views = sorted(panels)
    strays = [("model_b", FT.UNKNOWN, B_RADIUS, (22, 66))] * int(rng.choice([0, 1, 2], p=[0.40, 0.35, 0.25]))
    if dense and rng.random() < 0.55:
        strays.append(("model_a", FT.CALCIFICATION, A_RADIUS, (41, 68)))
    elif rng.random() < 0.25:
        strays.append(("model_a", FT.MASS, A_RADIUS, (24, 55)))
    for model_id, kind, (r_lo, r_hi), (s_lo, s_hi) in strays:   # marks away from every reference box
        laterality, view = views[int(rng.integers(len(views)))]
        radius = float(rng.uniform(r_lo, min(r_hi, r_lo + 0.03)))
        spot = _stray(rng, *breast[(laterality, view)], panels[(laterality, view)].shape, radius,
                      [b for b in boxes if (b.laterality, b.view) == (laterality, view)], taken[(laterality, view)])
        if spot:
            add(model_id, laterality, view, *spot, radius, rng.uniform(s_lo, s_hi), kind)

    outputs = []
    for spec in MODELS:
        version = version_on(spec, as_of)
        if version is None:
            continue
        mine = marks.get(spec.model_id, [])
        exam_score = max((m.score for m in mine), default=float(rng.uniform(3, 20)))
        outputs.append(AIOutput(exam_id=exam_id, model_id=spec.model_id, model_version=version,
                                exam_score=round(exam_score, 1), exam_flag=exam_score >= 50,
                                localization=spec.localization, marks=mine))
    return outputs
