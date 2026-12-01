"""Breast geometry in the canonical view frame.

One definition of "where breast tissue is", shared by the simulator (so simulated AI
marks always land inside tissue) and the synthetic image renderer (so the picture
matches the marks). Frame: x = 0 at the chest wall and grows toward the nipple;
y = 0 at the top of the view (CC: lateral, MLO: superior). Both run 0-1.

When real images arrive (EMBED), an adapter converts pixel coordinates into this frame.
"""

from __future__ import annotations

import numpy as np

from polare.contracts import Quadrant, View

MLO_UPPER_LOWER_SPLIT = 0.60   # y on the MLO view that separates upper from lower
CC_OUTER_INNER_SPLIT = 0.50    # y on the CC view that separates outer (lateral, top) from inner
CENTRAL_BAND = 0.06            # marks this close to a split count for either half
NIPPLE_TO_CHEST_CM = 12.0      # depth scale used to write and read "N cm from the nipple"


def skin_line(view: str | View, y):
    """Largest x that is still breast at height y (0 where there is no breast)."""
    y = np.asarray(y, dtype=float)
    if View(view) == View.CC:
        return 0.92 * np.sqrt(np.clip(1 - ((y - 0.5) / 0.46) ** 2, 0, None))
    bulge = 0.90 * np.sqrt(np.clip(1 - ((y - 0.60) / 0.38) ** 2, 0, None))
    upper = 0.40 + 0.90 * y                      # axillary tail above the breast mound
    return np.where(y < 0.40, upper, bulge)


def pectoral_line(view: str | View, y):
    """Edge of the pectoral muscle on the MLO view (0 on CC): tissue starts beyond it."""
    y = np.asarray(y, dtype=float)
    if View(view) == View.CC:
        return np.zeros_like(y)
    return np.clip(0.50 * (1 - y / 0.62), 0, None)


def inside_tissue(view: str | View, x: float, y: float) -> bool:
    return bool(pectoral_line(view, y) <= x <= skin_line(view, y))


def place(view: str | View, y: float, t: float) -> float:
    """x for a point a fraction t of the way from the chest-wall side of the tissue to the skin."""
    pect, skin = float(pectoral_line(view, y)), float(skin_line(view, y))
    lo, hi = pect + 0.04, 0.93 * skin
    if hi <= lo:   # very thin strip of tissue: stay in the middle of it
        return (pect + skin) / 2
    return float(lo + np.clip(t, 0, 1) * (hi - lo))


def depth_fraction(view: str | View, x: float, y: float) -> float:
    """Inverse of `place`: how far from the chest wall (0) toward the skin (1) a point sits."""
    pect, skin = float(pectoral_line(view, y)), float(skin_line(view, y))
    lo, hi = pect + 0.04, 0.93 * skin
    return 0.5 if hi <= lo else float(np.clip((x - lo) / (hi - lo), 0, 1))


def nipple_cm(t: float) -> float:
    return round((1 - t) * NIPPLE_TO_CHEST_CM, 1)


def depth_from_cm(cm: float) -> float:
    return float(np.clip(1 - cm / NIPPLE_TO_CHEST_CM, 0, 1))


def sample_site(rng, axillary: bool = False) -> dict:
    """A 3-D-consistent site: one y per view plus a shared depth fraction t."""
    if axillary:   # upper MLO only: axillary tail
        return {"y_cc": float(rng.uniform(0.15, 0.40)), "y_mlo": float(rng.uniform(0.14, 0.34)),
                "t": float(rng.uniform(0.25, 0.85))}
    y_cc = float(rng.choice([rng.uniform(0.18, 0.43), rng.uniform(0.57, 0.82)], p=[0.62, 0.38]))
    y_mlo = float(rng.choice([rng.uniform(0.34, 0.53), rng.uniform(0.67, 0.88)], p=[0.62, 0.38]))
    return {"y_cc": y_cc, "y_mlo": y_mlo, "t": float(rng.uniform(0.18, 0.88))}


def site_xy(site: dict, view: str | View) -> tuple[float, float]:
    y = site["y_cc"] if View(view) == View.CC else site["y_mlo"]
    return place(view, y, site["t"]), y


def site_quadrant(site: dict) -> Quadrant:
    upper = site["y_mlo"] < MLO_UPPER_LOWER_SPLIT
    outer = site["y_cc"] < CC_OUTER_INNER_SPLIT
    return {(True, True): Quadrant.UPPER_OUTER, (True, False): Quadrant.UPPER_INNER,
            (False, True): Quadrant.LOWER_OUTER, (False, False): Quadrant.LOWER_INNER}[(upper, outer)]


def site_depth(site: dict) -> str:
    return "posterior" if site["t"] < 0.33 else "middle" if site["t"] < 0.66 else "anterior"


def reported_xy(view: str | View, quadrant: str, depth: float | None = None) -> tuple[float, float]:
    """Where a pathology report places a lesion on one view: the middle of the half that view can show
    (CC: outer or inner, MLO: upper or lower) at the reported depth. Approximate by design, because a
    report gives a quadrant and a distance from the nipple, not a pixel."""
    if View(view) == View.CC:
        y = 0.30 if "outer" in quadrant else 0.70
    else:
        y = 0.43 if "upper" in quadrant else 0.78
    return place(view, y, 0.5 if depth is None else depth), y


def mark_half(view: str | View, y: float) -> str:
    """What a single view can say about location: CC gives outer/inner, MLO gives upper/lower."""
    if View(view) == View.CC:
        split, first, second = CC_OUTER_INNER_SPLIT, "outer", "inner"
    else:
        split, first, second = MLO_UPPER_LOWER_SPLIT, "upper", "lower"
    if abs(y - split) <= CENTRAL_BAND:
        return "central"
    return first if y < split else second
