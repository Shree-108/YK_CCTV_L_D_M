"""Is a readable picture fit to be judged for litter? (owner request 2026-12-10)

A picture that opens fine can still show nothing to judge: a finger or cloth over the lens, a picture too blurred to
make out small objects, or one too dark or too washed out to see the ground. Such a picture is INVALID: it is never
reported as "no litter". It becomes an ERROR screenshot (error_type ``invalid_image``), stored and exported like any
other picture that could not be checked (CSV status ``view_blocked``), with the reason in plain words.

The measure is the share of "structure edges": Canny edges of a 640-px grey copy after a Gaussian blur (sigma 3).
The blur removes sensor noise and JPEG grain, so only real shapes (kerbs, tiles, doors, objects) leave edges. Dark
pictures are first brightened with the same gamma as enhance.py (never CLAHE / sharpening: those turn the noise of a
covered lens back into edges). Two Canny settings:
    sensitive (15/40)  any visible shape at all          -> below SCENE_MIN: no scene (covered lens, fog, flat view)
    strict    (30/80)  crisp shapes only                 -> below SHARP_MIN: too blurred to see small objects
plus absolute brightness limits. The reason is then picked from brightness and large-scale variation.

Calibrated 2026-12-10. Real readable full frames (1,448 from dataset/ and storage/, day / night / indoor / outdoor,
plus every moment of three real store videos incl. the 2026-12-08 night video): sensitive >= 0.0237 (two deliberately
degraded reference copies 0.013), strict >= 0.0024, mean brightness 58-134. The reported covered-lens upload
(2026-12-10 screenshot): sensitive 0.0022, strict 0.0, large-scale variation 7.8 (real frames >= 15.6). Gaussian
blur sigma 8 / 14 of real frames: strict < 0.0015 for ~90 % / 100 %. Moderate motion blur is only partly caught.

``LDM_PICTURE_CHECK=off`` switches the check off (every readable picture is judged, as before).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from backend.service import enhance

WIDTH = 640
BLUR_SIGMA = 3.0
SENSITIVE, STRICT = (15, 40), (30, 80)   # Canny low / high
SCENE_MIN = 0.006          # sensitive edge share below which no scene is visible (real >= 0.0237, covered 0.0022)
SHARP_MIN = 0.0015         # strict edge share below which the picture is too blurred (real >= 0.0024)
ALWAYS_DARK, ALWAYS_BRIGHT = 20.0, 240.0  # raw mean brightness outside which nothing can be judged (real 58-134)
COVERED_COARSE = 14.0      # grey std of a 32-px-wide copy below which the view is one smooth glow (real >= 15.6)
DARK_MEAN = 35.0           # raw mean below which a structureless picture is reported "too dark"
BRIGHT_MEAN = 215.0        # raw mean above which a structureless picture is reported "too bright"

MESSAGES = {
    "BLOCKED": "the camera lens is covered or blocked: no scene is visible",
    "BLURRY": "the picture is too blurred to see objects on the ground",
    "TOO_DARK": "the picture is too dark to see the ground",
    "TOO_BRIGHT": "the picture is too bright (washed out) to see the ground",
}


@dataclass(frozen=True)
class Measures:
    edges: float               # sensitive structure-edge share (0-1)
    sharp: float               # strict structure-edge share (0-1)
    coarse: float              # large-scale brightness variation
    mean: float                # raw mean brightness (0-255)


@dataclass(frozen=True)
class Invalid:
    code: str                  # BLOCKED / BLURRY / TOO_DARK / TOO_BRIGHT
    measures: Measures

    @property
    def message(self) -> str:
        return MESSAGES[self.code]

    @property
    def error(self) -> str:
        """Reason text stored with the screenshot (CSV remark ``view blocked: <error>``)."""
        return f"invalid image - {self.message}"


def disabled() -> bool:
    return os.environ.get("LDM_PICTURE_CHECK", "on").strip().lower() in ("off", "0", "false", "no")


def measure(img: np.ndarray) -> Measures:
    h, w = img.shape[:2]
    small = cv2.resize(img, (WIDTH, max(16, round(h * WIDTH / w))), interpolation=cv2.INTER_AREA) if w != WIDTH else img
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    mean = float(grey.mean())
    if mean < enhance.DARK_MEAN:
        grey = enhance._gamma(grey, mean)                   # noqa: SLF001 - same brightening as the detector input
    blurred = cv2.GaussianBlur(grey, (0, 0), BLUR_SIGMA)
    edges = float((cv2.Canny(blurred, *SENSITIVE) > 0).mean())
    sharp = float((cv2.Canny(blurred, *STRICT) > 0).mean())
    tiny = cv2.resize(grey, (32, max(4, round(grey.shape[0] * 32 / grey.shape[1]))), interpolation=cv2.INTER_AREA)
    return Measures(edges, sharp, float(tiny.std()), mean)


def check(img: np.ndarray) -> Optional[Invalid]:
    """Why ``img`` (BGR, raw - before enhance) cannot be judged, or None when it can."""
    if disabled():
        return None
    m = measure(img)
    if m.mean < ALWAYS_DARK:
        return Invalid("TOO_DARK", m)
    if m.mean > ALWAYS_BRIGHT:
        return Invalid("TOO_BRIGHT", m)
    if m.edges >= SCENE_MIN and m.sharp >= SHARP_MIN:
        return None
    if m.mean < DARK_MEAN:
        code = "TOO_DARK"
    elif m.mean > BRIGHT_MEAN:
        code = "TOO_BRIGHT"
    elif m.coarse < COVERED_COARSE:
        code = "BLOCKED"
    else:
        code = "BLURRY"
    return Invalid(code, m)
