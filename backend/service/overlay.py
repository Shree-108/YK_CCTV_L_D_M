"""Camera text overlays (camera name, date / time stamp) burned into CCTV pictures.

The detector sometimes scores the white or black characters of "Camera 08" / "2026-12-08 21:14:05" as litter. Overlay
text sits in the top or bottom band of the picture and looks like a row of several small, equally tall, high-contrast
strokes. A detection mostly inside such a row is rejected (reason ``camera_overlay``).

How a row is found (per band, top and bottom ``BAND`` of the picture):
    white top-hat / black-hat (bright or dark strokes on any background) -> threshold -> the strokes;
    strokes joined horizontally -> candidate rows; a row is overlay text when it is wide (>= 2.5 x its height), its
    height is 1-9 % of the picture and it holds at least ``MIN_CHARS`` separate strokes of similar height.
Tile joints and kerbs are long single strokes; litter is one or two blobs - neither is a row of characters.
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

BAND = 0.16                   # share of the picture height searched at the top and at the bottom
MIN_CHARS = 4                 # separate strokes a text row needs
STROKE = 55                   # top-hat / black-hat level that counts as a character stroke
MIN_OVERLAP = 0.5             # share of a detection inside an overlay row for it to be rejected


def _rows(band: np.ndarray, y0: int, h_img: int) -> list[tuple[int, int, int, int]]:
    bh, bw = band.shape[:2]
    k = max(9, round(h_img * 0.03)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    tophat = cv2.morphologyEx(band, cv2.MORPH_TOPHAT, kernel)
    blackhat = cv2.morphologyEx(band, cv2.MORPH_BLACKHAT, kernel)
    out: list[tuple[int, int, int, int]] = []
    for strokes in ((tophat > STROKE).astype(np.uint8), (blackhat > STROKE).astype(np.uint8)):
        if strokes.mean() < 0.002:
            continue
        join = cv2.morphologyEx(strokes, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, round(h_img * 0.025)), 3)))
        n, _lab, stats, _c = cv2.connectedComponentsWithStats(join, connectivity=8)
        for i in range(1, n):
            x, y, w, h, _a = stats[i]
            if not (0.01 * h_img <= h <= 0.09 * h_img) or w < 2.5 * h:
                continue
            sub = strokes[y:y + h, x:x + w]
            m, _l2, st2, _c2 = cv2.connectedComponentsWithStats(sub, connectivity=8)
            hs = [int(st2[j][3]) for j in range(1, m) if st2[j][3] >= 0.35 * h]
            if len(hs) < MIN_CHARS or np.std(hs) > 0.35 * np.mean(hs):
                continue
            pad = max(2, h // 4)
            out.append((max(0, x - pad), max(0, y0 + y - pad), min(bw, x + w + pad), min(y0 + bh, y0 + y + h + pad)))
    return out


def find(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Overlay text rows of a BGR picture, as (x1, y1, x2, y2) in its pixels."""
    if img is None or img.size == 0:
        return []
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h = grey.shape[0]
    b = max(8, round(h * BAND))
    return _rows(grey[:b], 0, h) + _rows(grey[h - b:], h - b, h)


def inside(bbox: Sequence[float], rows: Sequence[tuple[int, int, int, int]], share: float = MIN_OVERLAP) -> bool:
    """True when at least ``share`` of the box lies inside the overlay rows."""
    x1, y1, x2, y2 = bbox
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if not area:
        return False
    hit = sum(max(0.0, min(x2, r[2]) - max(x1, r[0])) * max(0.0, min(y2, r[3]) - max(y1, r[1])) for r in rows)
    return hit / area >= share
