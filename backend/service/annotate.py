"""Annotated result image of the S3 analysis service (owner brief 2026-12-06).

Shows only what the operator needs, on the unchanged CCTV picture (no wash, no tint, no enhancement):
  * the monitored pavement: a thin outline (no fill)
  * validated litter only: red-orange boxes with ``Food Wrapper 72%`` (labels never stacked over each other)
  * one status banner: LITTER DETECTED (n) in red, NO LITTER DETECTED - CLEAN in green, or NOT ANALYSED (reason)
Rejected boxes, scores below the rules, "review" or "possible" annotations are never drawn.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import cv2
import numpy as np

from backend.detection.types import Detection
from backend.services.visualization import _tag, display_name

FONT = cv2.FONT_HERSHEY_SIMPLEX
LITTER = (0, 80, 255)            # BGR red-orange
CLEAN = (60, 160, 40)            # BGR green
ERROR = (40, 40, 40)             # BGR dark grey
ROI_LINE = (255, 140, 30)        # BGR blue outline of the monitored pavement


def _scale(img: np.ndarray) -> float:
    return max(0.6, img.shape[1] / 1280)


def _roi_outline(img: np.ndarray, polygons: Sequence[dict[str, Any]], s: float) -> None:
    h, w = img.shape[:2]
    thick = max(2, int(round(2 * s)))
    for p in polygons or []:
        for ring in [p.get("points") or []] + list(p.get("holes") or []):
            if len(ring) >= 3:
                pts = np.array([[round(x * (w - 1)), round(y * (h - 1))] for x, y in ring], np.int32)
                cv2.polylines(img, [pts], True, ROI_LINE, thick, cv2.LINE_AA)


def _banner(img: np.ndarray, text: str, color: tuple[int, int, int], sub: str, s: float) -> tuple[int, int, int, int]:
    fs = 0.75 * s
    (tw, th), base = cv2.getTextSize(text, FONT, fs, max(1, int(2 * s)))
    (sw, sh), _ = cv2.getTextSize(sub, FONT, 0.45 * s, 1) if sub else ((0, 0), 0)
    pad = int(10 * s)
    bw, bh = max(tw, sw) + 2 * pad, th + base + 2 * pad + (sh + int(6 * s) if sub else 0)
    x, y = int(8 * s), int(8 * s)
    cv2.rectangle(img, (x, y), (x + bw, y + bh), color, -1)
    cv2.putText(img, text, (x + pad, y + pad + th), FONT, fs, (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
    if sub:
        cv2.putText(img, sub, (x + pad, y + pad + th + base + sh + int(4 * s)), FONT, 0.45 * s, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return (x, y, x + bw, y + bh)


def annotate(frame: np.ndarray, litter: Sequence[Detection], *, polygons: Optional[Sequence[dict[str, Any]]] = None,
             error: Optional[str] = None, caption: str = "") -> np.ndarray:
    """A copy of ``frame`` with the result drawn. ``litter``: validated boxes only. ``error``: operational error
    (the picture could not be analysed) - then no box is drawn and the banner says why."""
    img = frame.copy()
    s = _scale(img)
    if polygons:
        _roi_outline(img, polygons, s)
    if error:
        r = _banner(img, "NOT ANALYSED", ERROR, error[:90], s)
    elif litter:
        n = len(litter)
        r = _banner(img, f"LITTER DETECTED ({n})", LITTER, caption, s)
    else:
        r = _banner(img, "NO LITTER DETECTED - CLEAN", CLEAN, caption, s)
    placed: list[tuple[int, int, int, int]] = [r]
    if not error:
        thick = max(2, int(round(2 * s)))
        for d in litter:
            x1, y1, x2, y2 = (int(round(v)) for v in d.bbox)
            pad = max(2, int(3 * s))                      # small litter stays visible: box drawn just outside it
            cv2.rectangle(img, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), LITTER, thick, cv2.LINE_AA)
        boxes = [(int(d.bbox[0]), int(d.bbox[1]), int(d.bbox[2]), int(d.bbox[3])) for d in litter]
        for d in litter:
            _tag(img, f"{display_name(d.cls_name)} {d.confidence:.0%}", int(d.bbox[0]), int(d.bbox[1]) - 4, LITTER,
                 0.5 * s, placed, boxes)
    return img
