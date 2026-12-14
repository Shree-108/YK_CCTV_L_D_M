"""Result picture of the S3 analysis service (owner brief 2026-12-08, Uniform Detection style, for litter).

    * a red-orange box around every piece of validated litter
    * a solid tag on each box: "Litter 1", "Litter 2", ... in bold white on the box colour, sized to the picture
    * one summary tag in the top-left corner: "LITTER FOUND – 3 ITEMS" (red-orange) or "NO LITTER FOUND" (green)
    * nothing else: no confidence numbers, no region outline, no captions or technical text
Boxes and tags stay inside the picture and tags never cover each other or the summary tag. Rejected boxes are never
drawn. Text is drawn with a bold TrueType font (Pillow) when one is available, else OpenCV's built-in font.
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from backend.detection.types import Detection

LITTER = (255, 72, 0)            # RGB red-orange
CLEAN = (22, 163, 74)            # RGB green
ERROR = (64, 64, 64)             # RGB dark grey
WHITE = (255, 255, 255)

FONTS = ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf")

Rect = tuple[int, int, int, int]


@functools.lru_cache(maxsize=32)
def _font(px: int) -> Any:
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for f in FONTS:
        if f.startswith("/") or ":" in f:
            if not Path(f).is_file():
                continue
        try:
            return ImageFont.truetype(f, px)
        except OSError:
            continue
    try:
        return ImageFont.load_default(px)
    except Exception:  # noqa: BLE001 - very old Pillow
        return None


def _overlaps(a: Rect, b: Rect) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class _Painter:
    """Draws on an RGB copy with Pillow (bold font) or falls back to OpenCV."""

    def __init__(self, bgr: np.ndarray) -> None:
        self.h, self.w = bgr.shape[:2]
        side = min(self.w, self.h)
        self.tag_px = max(14, round(side * 0.032))
        self.sum_px = max(16, round(side * 0.040))
        self.thick = max(2, round(side / 300))
        self.pil = None
        if _font(self.tag_px) is not None:
            from PIL import Image, ImageDraw
            self.pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            self.draw = ImageDraw.Draw(self.pil)
        else:
            self.cv = bgr.copy()

    def size(self, text: str, px: int) -> tuple[int, int, int]:
        """(width, height, y offset) of the text's ink."""
        if self.pil is not None:
            l, t, r, b = self.draw.textbbox((0, 0), text, font=_font(px))
            return r - l, b - t, t
        s = px / 22
        (tw, th), _b = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, s, max(1, round(s * 2)))
        return tw, th, 0

    def box(self, r: Rect, color: tuple[int, int, int]) -> None:
        x1, y1, x2, y2 = r
        if self.pil is not None:
            self.draw.rectangle([x1, y1, x2, y2], outline=color, width=self.thick)
        else:
            cv2.rectangle(self.cv, (x1, y1), (x2, y2), color[::-1], self.thick, cv2.LINE_AA)

    def tag(self, r: Rect, text: str, px: int, color: tuple[int, int, int], pad: tuple[int, int]) -> None:
        x1, y1, x2, y2 = r
        if self.pil is not None:
            self.draw.rounded_rectangle([x1, y1, x2, y2], radius=max(2, px // 6), fill=color)
            _w, _h, top = self.size(text, px)
            self.draw.text((x1 + pad[0], y1 + pad[1] - top), text, font=_font(px), fill=WHITE)
        else:
            s = px / 22
            cv2.rectangle(self.cv, (x1, y1), (x2, y2), color[::-1], -1)
            cv2.putText(self.cv, text, (x1 + pad[0], y2 - pad[1]), cv2.FONT_HERSHEY_DUPLEX, s, WHITE,
                        max(1, round(s * 2)), cv2.LINE_AA)

    def result(self) -> np.ndarray:
        if self.pil is not None:
            return cv2.cvtColor(np.asarray(self.pil), cv2.COLOR_RGB2BGR)
        return self.cv


def _label_rect(p: _Painter, text: str, px: int) -> tuple[int, int, tuple[int, int]]:
    tw, th, _t = p.size(text, px)
    padx, pady = max(5, px // 3), max(3, px // 4)
    return tw + 2 * padx, th + 2 * pady, (padx, pady)


def _place(want: Sequence[tuple[int, int]], tw: int, th: int, w: int, h: int, taken: list[Rect]) -> Rect:
    """First candidate position (clamped inside the picture) that covers no earlier tag; else slide downwards."""
    def clamp(x: int, y: int) -> Rect:
        x = max(0, min(x, w - tw))
        y = max(0, min(y, h - th))
        return (x, y, x + tw, y + th)
    for x, y in want:
        r = clamp(x, y)
        if not any(_overlaps(r, t) for t in taken):
            return r
    x, y = want[0]
    r = clamp(x, y)
    for _ in range(60):
        hits = [t for t in taken if _overlaps(r, t)]
        if not hits:
            return r
        r = clamp(r[0], max(t[3] for t in hits) + 2)
        if r[3] >= h and any(_overlaps(r, t) for t in taken):     # bottom reached: try the next column
            r = clamp(r[2] + 2, want[0][1])
    return r


def annotate(frame: np.ndarray, litter: Sequence[Detection], *, error: Optional[str] = None,
             label: Optional[str] = None, **_ignored: Any) -> np.ndarray:
    """A copy of ``frame`` with the result drawn. ``litter``: validated boxes only. ``error``: the picture could not
    be checked (only a grey tag is drawn: ``label``, default "COULD NOT CHECK")."""
    p = _Painter(frame)
    w, h = p.w, p.h
    if error:
        summary, color = label or "COULD NOT CHECK", ERROR
    elif litter:
        n = len(litter)
        summary, color = f"LITTER FOUND – {n} ITEM{'S' if n != 1 else ''}", LITTER
    else:
        summary, color = "NO LITTER FOUND", CLEAN
    m = max(6, round(min(w, h) * 0.015))
    sw, sh, spad = _label_rect(p, summary, p.sum_px)
    if sw > w - 2 * m:                                    # very small picture: shrink the summary to fit
        px = max(10, int(p.sum_px * (w - 2 * m) / sw))
        sw, sh, spad = _label_rect(p, summary, px)
    else:
        px = p.sum_px
    srect = (m, m, m + sw, m + sh)
    taken: list[Rect] = [srect]
    if not error:
        order = sorted(litter, key=lambda d: (d.bbox[0], d.bbox[1]))   # numbered left to right
        boxes: list[Rect] = []
        for d in order:
            x1, y1, x2, y2 = (int(round(v)) for v in d.bbox)
            g = p.thick + 1                               # small litter stays visible: box drawn just outside it
            boxes.append((max(0, x1 - g), max(0, y1 - g), min(w - 1, x2 + g), min(h - 1, y2 + g)))
        for b in boxes:
            p.box(b, LITTER)
        for i, b in enumerate(boxes, start=1):
            text = f"Litter {i}"
            tw, th, pad = _label_rect(p, text, p.tag_px)
            x1, y1, x2, y2 = b
            r = _place([(x1, y1 - th), (x1, y2 + 1), (x2 - tw, y1 - th), (x1, y1)], tw, th, w, h, taken)
            p.tag(r, text, p.tag_px, LITTER, pad)
            taken.append(r)
    p.tag(srect, summary, px, color, spad)
    return p.result()
