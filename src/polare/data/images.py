"""Synthetic mammogram renderer, and the seam where real images will plug in.

There are no patient images in this repo. Until an EMBED subset is connected, the
reading room draws a procedural picture from the simulator's scene description
(density, implants, lesions, scars): good enough to show where a mark sits, and
obviously not a real mammogram. Every panel is labeled "synthetic" in the UI.

Images are rendered in the canonical frame (chest wall on the left). The UI mirrors
right-breast views so the two breasts hang back to back.

To use real images: implement `ImageProvider.view()` for your source, returning a
grayscale uint8 array in the canonical frame, and convert mark coordinates with the
same transform. Keep real pixels under real_data/ (gitignored), never in git.
"""

from __future__ import annotations

import zlib
from typing import Protocol

import numpy as np

from polare.data import geometry as geo

HEIGHT, WIDTH = 500, 400   # 5:4, like a mammography detector
DENSITY_FILL = {"A": 0.10, "B": 0.30, "C": 0.56, "D": 0.80}


class ImageProvider(Protocol):
    """Anything that can return one view of one exam as a grayscale uint8 array (canonical frame)."""

    def view(self, exam_id: str, laterality: str, view: str) -> np.ndarray: ...


def _seed(*parts: str) -> int:
    return zlib.crc32("|".join(parts).encode())


def _field(rng, beta: float, shape=(HEIGHT, WIDTH)) -> np.ndarray:
    """Smooth random field with a 1/f^beta spectrum, scaled to 0-1 (tissue-like texture)."""
    fy, fx = np.fft.fftfreq(shape[0])[:, None], np.fft.rfftfreq(shape[1])[None, :]
    f = np.sqrt(fy ** 2 + fx ** 2)
    f[0, 0] = 1.0
    spectrum = (rng.normal(size=f.shape) + 1j * rng.normal(size=f.shape)) / f ** beta
    spectrum[0, 0] = 0
    out = np.fft.irfft2(spectrum, s=shape)
    lo, hi = np.percentile(out, [1, 99])
    return np.clip((out - lo) / (hi - lo), 0, 1)


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur. Padded with edge values so the chest wall does not wrap around to the far side."""
    pad = int(4 * sigma)
    big = np.pad(img, pad, mode="edge")
    fy, fx = np.fft.fftfreq(big.shape[0])[:, None], np.fft.rfftfreq(big.shape[1])[None, :]
    out = np.fft.irfft2(np.fft.rfft2(big) * np.exp(-2 * (np.pi * sigma) ** 2 * (fy ** 2 + fx ** 2)), s=big.shape)
    return out[pad:-pad, pad:-pad]


def _blob(yy, xx, cx, cy, r) -> np.ndarray:
    return np.exp(-(((xx - cx) ** 2 + ((yy - cy) * HEIGHT / WIDTH) ** 2) / (2 * r * r)))


def _draw_lesion(img, rng, yy, xx, kind: str, cx: float, cy: float, suspicious: bool) -> None:
    aspect = HEIGHT / WIDTH
    if kind == "mass":
        r = 0.030 if suspicious else 0.026
        img += (0.34 if suspicious else 0.24) * _blob(yy, xx, cx, cy, r)
        if suspicious:   # spiculated margin
            for ang in rng.uniform(0, 2 * np.pi, 9):
                t = np.linspace(r, r * rng.uniform(2.0, 3.2), 26)
                px = ((cx + t * np.cos(ang)) * WIDTH).astype(int)
                py = ((cy + t * np.sin(ang) / aspect) * HEIGHT).astype(int)
                ok = (px >= 0) & (px < WIDTH) & (py >= 0) & (py < HEIGHT)
                img[py[ok], px[ok]] += 0.16 * (1 - (t[ok] - r) / (t[-1] - r))
    elif kind == "calcification":
        n = int(rng.integers(9, 17)) if suspicious else int(rng.integers(4, 8))
        px = ((cx + rng.normal(0, 0.016, n)) * WIDTH).astype(int)
        py = ((cy + rng.normal(0, 0.016, n) / aspect) * HEIGHT).astype(int)
        for x, y in zip(px, py):
            if 1 <= x < WIDTH - 1 and 1 <= y < HEIGHT - 1:
                img[y, x] += 0.75
                img[y, x + int(rng.integers(0, 2))] += 0.45
    elif kind == "asymmetry":
        img += 0.17 * _blob(yy, xx, cx, cy, 0.060)
    else:   # architectural distortion: thin lines radiating from a point, no central mass
        for ang in rng.uniform(0, 2 * np.pi, 14):
            t = np.linspace(0.006, rng.uniform(0.05, 0.085), 40)
            px = ((cx + t * np.cos(ang)) * WIDTH).astype(int)
            py = ((cy + t * np.sin(ang) / aspect) * HEIGHT).astype(int)
            ok = (px >= 0) & (px < WIDTH) & (py >= 0) & (py < HEIGHT)
            img[py[ok], px[ok]] += 0.15 * (1 - t[ok] / t[-1])


def render_view(scene: dict, laterality: str, view: str) -> np.ndarray:
    """One synthetic view as uint8 grayscale in the canonical frame. Deterministic per exam and view."""
    rng = np.random.default_rng(_seed(scene["exam_id"], laterality, view))
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    yy, xx = (yy + 0.5) / HEIGHT, (xx + 0.5) / WIDTH
    skin = geo.skin_line(view, yy)
    inside = _blur((xx <= skin).astype(float), 5.0)
    thickness = np.clip((inside - 0.5) * 2.4, 0, 1) ** 0.55          # thinner toward the skin line

    coarse, mid, fine = _field(rng, 2.3), _field(rng, 1.7), _field(rng, 1.15)
    center = 0.5 if view == "CC" else 0.60                           # glandular tissue sits behind the nipple
    prior = np.exp(-((yy - center) / 0.27) ** 2) * (0.30 + 0.70 * np.clip(xx / np.maximum(skin, 0.05), 0, 1))
    fill = DENSITY_FILL.get(scene.get("density", "B"), 0.30)
    gland = np.clip((0.50 * coarse + 0.50 * mid + 0.55 * prior - (1.02 - fill)) / 0.42, 0, 1) ** 1.3
    strands = (1 - np.abs(2 * fine - 1)) ** 4                         # ligaments and ducts as thin ridges
    img = 0.17 + 0.05 * coarse + gland * (0.30 + 0.22 * mid + 0.10 * fine) + strands * (0.07 + 0.09 * gland)

    def site(place):
        x, y = geo.site_xy(place["site"], view)
        return x, y

    for lesion in scene.get("lesions", []):
        if lesion["laterality"] == laterality:
            _draw_lesion(img, rng, yy, xx, lesion["finding_type"], *site(lesion), lesion.get("suspicious", True))
    scar = scene.get("scar")
    if scar and scar["laterality"] == laterality:
        cx, cy = site(scar)
        _draw_lesion(img, rng, yy, xx, "architectural_distortion", cx, cy, False)
        img += 0.10 * _blob(yy, xx, cx, cy, 0.018)
    clip = scene.get("clip")
    if clip and clip["laterality"] == laterality:
        cx, cy = site(clip)
        px, py = int(cx * WIDTH), int(cy * HEIGHT)
        img[max(py - 3, 0):py + 3, max(px - 1, 0):px + 2] = 1.3          # biopsy marker
    hs = scene.get("hs")
    if hs and hs["laterality"] == laterality and view == "MLO":
        cx, cy = site(hs)
        for _ in range(3):
            img += 0.20 * _blob(yy, xx, cx + rng.normal(0, 0.03), cy + rng.normal(0, 0.03), 0.016)

    img = img * (0.30 + 0.70 * thickness)
    if scene.get("implants"):
        cy = 0.50 if view == "CC" else 0.58
        imp = np.clip((1 - np.sqrt(((xx - 0.10) / 0.42) ** 2 + ((yy - cy) / 0.30) ** 2)) / 0.05, 0, 1)
        img = img * (1 - imp) + imp * (0.90 + 0.04 * coarse)
    if view == "MLO":
        pect = np.clip((geo.pectoral_line(view, yy) - xx) / 0.02, 0, 1)
        img = img * (1 - pect) + pect * (0.58 + 0.10 * coarse + 0.05 * (1 - yy))
    img += rng.normal(0, 0.012, img.shape)                           # quantum mottle
    img = np.clip(img, 0, 1) ** 0.92 * np.clip(inside * 6 - 2.4, 0, 1)   # black outside the skin line
    return (img * 255).astype(np.uint8)


class SyntheticImages:
    """ImageProvider backed by the simulator's answer key (see loaders.World.sim_truth)."""

    def __init__(self, truth: dict[str, dict]):
        self.truth = truth

    def scene(self, exam_id: str) -> dict:
        t = self.truth.get(exam_id, {})
        lesions = []
        if t.get("cancer"):
            lesions.append({"laterality": t["laterality"], "site": t["site"], "finding_type": t["finding_type"],
                            "suspicious": True})
        if t.get("mimic"):
            lesions.append({**t["mimic"], "suspicious": False})
        return {"exam_id": exam_id, "density": t.get("density", "B"), "implants": t.get("implants", False),
                "lesions": lesions, "scar": t.get("scar"), "clip": t.get("clip"), "hs": t.get("hs")}

    def view(self, exam_id: str, laterality: str, view: str) -> np.ndarray:
        return render_view(self.scene(exam_id), laterality, view)
