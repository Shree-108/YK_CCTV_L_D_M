"""Picture clean-up before litter detection (owner brief 2026-12-08: detection must work on night CCTV too).

Night / IR CCTV is dark, grey, low in contrast, noisy and soft. The detector was trained mostly on day pictures, so
a poor frame is first made readable:

    grey / IR picture      -> one clean grey channel copied to all three (no false colour noise)
    dark                   -> gamma brightening towards a mid-grey mean
    noisy (dark) picture   -> light edge-preserving denoise (bilateral)
    low contrast / dark    -> CLAHE on the lightness channel only (colours are kept)
    soft / blurry          -> unsharp mask

A good day picture is returned UNCHANGED (same pixels, so day results are exactly as before). The analysed picture
(and the one the boxes are drawn on) is the improved one; the stored original stays the raw frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

WIDTH = 640                   # measurements on a 640-px-wide copy (fast, size independent)
DARK_MEAN = 85.0              # mean grey level below which the picture is "dark"
LOW_STD = 38.0                # grey std below which the picture has "low contrast"
SOFT_LAPLACIAN = 90.0         # Laplacian variance below which the picture is "soft / blurry"
GREY_CHROMA = 6.0             # mean |a|+|b| distance from neutral below which the picture is grey / IR


@dataclass
class Quality:
    mean: float
    std: float
    sharpness: float          # Laplacian variance of the 640-px grey copy
    chroma: float
    reasons: list[str] = field(default_factory=list)

    @property
    def low(self) -> bool:
        return bool(self.reasons)

    @property
    def grey(self) -> bool:
        return "grey" in self.reasons

    def as_dict(self) -> dict[str, object]:
        return {"mean": round(self.mean, 1), "std": round(self.std, 1), "sharpness": round(self.sharpness, 1),
                "chroma": round(self.chroma, 2), "low_quality": self.low, "reasons": list(self.reasons)}


def _small(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= WIDTH:
        return img
    return cv2.resize(img, (WIDTH, max(8, round(h * WIDTH / w))), interpolation=cv2.INTER_AREA)


def assess(img: np.ndarray) -> Quality:
    """Brightness, contrast, sharpness and colour of a BGR picture, with the reasons it is a poor picture."""
    small = _small(img)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = float((np.abs(lab[..., 1] - 128) + np.abs(lab[..., 2] - 128)).mean())
    q = Quality(float(grey.mean()), float(grey.std()), float(cv2.Laplacian(grey, cv2.CV_64F).var()), chroma)
    if q.mean < DARK_MEAN:
        q.reasons.append("dark")
    if q.std < LOW_STD:
        q.reasons.append("low_contrast")
    if q.sharpness < SOFT_LAPLACIAN:
        q.reasons.append("blurry")
    if q.chroma < GREY_CHROMA:
        q.reasons.append("grey")
    return q


def _gamma(img: np.ndarray, mean: float) -> np.ndarray:
    """Brighten so the mean moves towards ~45 % grey (never darkens)."""
    m = min(max(mean, 1.0), 254.0) / 255.0
    g = float(np.clip(np.log(0.45) / np.log(m), 0.35, 1.0))
    if g >= 0.98:
        return img
    lut = np.clip(((np.arange(256) / 255.0) ** g) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def enhance(img: np.ndarray, q: Optional[Quality] = None) -> tuple[np.ndarray, Quality]:
    """(picture to analyse, its quality). A good picture is returned as the same array, untouched."""
    q = q or assess(img)
    if not q.low:
        return img, q
    # IR / monochrome: one grey channel all the way (no false colour), copied to three channels at the end
    out = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if q.grey else img
    if "dark" in q.reasons:
        out = _gamma(out, q.mean)
        out = cv2.bilateralFilter(out, 5, 30, 5)          # brightening lifts sensor noise: remove it, keep edges
    if "dark" in q.reasons or "low_contrast" in q.reasons:
        tiles = max(4, min(12, round(out.shape[1] / 160)))
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(tiles, tiles))
        if out.ndim == 2:
            out = clahe.apply(out)
        else:                                             # lightness only: colours are kept
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            lab[..., 0] = clahe.apply(lab[..., 0])
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if "blurry" in q.reasons or "dark" in q.reasons:
        sigma = max(1.0, out.shape[1] / 900)
        blur = cv2.GaussianBlur(out, (0, 0), sigma)
        out = cv2.addWeighted(out, 1.6, blur, -0.6, 0)
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    return out, q


def score(q: Quality) -> float:
    """How clear a frame is (higher = clearer): sharpness, damped for very dark / very bright pictures."""
    light = 1.0 if 45 <= q.mean <= 215 else max(0.15, 1 - abs(q.mean - (45 if q.mean < 45 else 215)) / 60)
    return q.sharpness * light * (0.5 + min(q.std, 60) / 120)
