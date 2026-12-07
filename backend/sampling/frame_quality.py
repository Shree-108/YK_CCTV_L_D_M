"""Is a decoded video frame a real picture? Checked before a screenshot is saved and before inference.

Two kinds of frame carry no evidence and must never be reported as "no litter":
  decoder grey fill  where the data a frame depends on is missing (a gap in an NVR recording, or a decoder
                     started inside a group of pictures) H.264/HEVC decoders paint flat neutral mid-grey.
  blank picture      (nearly) one flat colour: covered lens, "no video" screen, complete darkness.

Both are recognised from 16x16 blocks of a 640-px-wide copy. Thresholds adapted from the Yatrikart UDM
(calibrated there on 14,000+ sequentially decoded NVR frames: readable frames had 0 % grey-fill blocks,
broken ones 50 % or more).
"""
from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

WIDTH, BLOCK = 640, 16
FLAT_STD = 3.0             # brightness std inside a block (0-255 levels)
GREY_MID, GREY_TOL, NEUTRAL = 128, 20, 6
GREY_FILL_LIMIT = 0.25     # share of the picture painted with decoder grey fill
BLANK_LIMIT = 0.98         # share of the picture that is flat (any colour)


def problem(frame: Optional[np.ndarray]) -> Optional[str]:
    """Why ``frame`` (BGR) is not a usable picture, or None when it is readable."""
    if frame is None or getattr(frame, "size", 0) == 0 or frame.ndim != 3 or min(frame.shape[:2]) < BLOCK:
        return "the decoder returned no usable image data"
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (WIDTH, max(BLOCK, round(h * WIDTH / w))), interpolation=cv2.INTER_AREA)
    ycc = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    bh, bw = ycc.shape[0] // BLOCK, WIDTH // BLOCK
    blocks = ycc[:bh * BLOCK, :bw * BLOCK].reshape(bh, BLOCK, bw, BLOCK, 3).swapaxes(1, 2).reshape(bh, bw, -1, 3)
    y, chroma = blocks[..., 0], np.abs(blocks[..., 1:] - 128).max(axis=-1)
    flat = y.std(axis=-1) < FLAT_STD
    grey = flat & (np.abs(y.mean(axis=-1) - GREY_MID) < GREY_TOL) & (chroma.mean(axis=-1) < NEUTRAL)
    if grey.mean() >= GREY_FILL_LIMIT:
        return (f"corrupted frame: {grey.mean():.0%} of the picture is decoder grey fill (the video data this "
                "frame depends on is missing, e.g. a gap in the recording)")
    if flat.mean() >= BLANK_LIMIT:
        return "blank frame: the picture is one flat colour (no video signal, covered lens or complete darkness)"
    return None


# ---------------------------------------------------------------------- decode damage (analysis service)
# Two further kinds of HEVC/H.264 decode damage seen in real NVR exports (2026-12-06, 20261102_180402 export):
#   colour garbage   a missing reference frame painted as saturated magenta over most of the picture
#   smear            rows below the last good slice repeated / smeared: the picture has almost no detail left
# Measured on readable store frames (day, night, indoor, 640x360 to 2592x1904): magenta share <= 0.12 (red night
# lighting), texture-less share (block std < 1.0) <= 0.13 on the 51 audit screenshots. Damaged frame: magenta 0.86,
# texture-less 0.60. Real sensor noise keeps block std above ~1.3 even on smooth surfaces.
MAGENTA_LIMIT = 0.40       # share of strongly saturated magenta pixels
TEXTURELESS_STD = 1.0      # brightness std inside a 16x16 block below which the block carries no detail
TEXTURELESS_LIMIT = 0.50   # share of such blocks


def integrity_problem(frame: Optional[np.ndarray]) -> Optional[str]:
    """Why ``frame`` cannot be analysed (corrupted / blank / decode damage), or None. ``problem()`` first, then the
    decode-damage rules above. A frame reported here is an operational error, never "no litter"."""
    p = problem(frame)
    if p:
        return p
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (WIDTH, max(BLOCK, round(h * WIDTH / w))), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    magenta = float(((hsv[..., 0] >= 140) & (hsv[..., 0] <= 170) & (hsv[..., 1] > 100) & (hsv[..., 2] > 120)).mean())
    if magenta >= MAGENTA_LIMIT:
        return f"corrupted frame: {magenta:.0%} of the picture is decoder colour garbage (missing video data)"
    y = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bh = y.shape[0] // BLOCK
    blocks = y[:bh * BLOCK, :WIDTH].reshape(bh, BLOCK, WIDTH // BLOCK, BLOCK).swapaxes(1, 2).reshape(bh, WIDTH // BLOCK, -1)
    flat = float((blocks.std(axis=-1) < TEXTURELESS_STD).mean()) if bh else 0.0
    if flat >= TEXTURELESS_LIMIT:
        return (f"unusable frame: {flat:.0%} of the picture has no image detail (decoder smear, washed-out or "
                "covered view)")
    return None


# ---------------------------------------------------------------------- view quality (reporting only)
def view_metrics(frame: np.ndarray) -> dict[str, float]:
    """Sharpness (Laplacian variance), mean brightness and grey std of a 640-px-wide grey copy of ``frame``."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (WIDTH, max(BLOCK, round(h * WIDTH / w))), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    return {"laplacian_var": float(cv2.Laplacian(grey, cv2.CV_64F).var()), "mean": float(grey.mean()),
            "std": float(grey.std())}


def view_blocked_reason(frame: Optional[np.ndarray], q: Any) -> Optional[str]:
    """Why a screenshot shows no usable view of the scene, or None. ``q`` is ViewQualitySettings (thresholds).
    Used by the dashboard import rows only (``view_blocked``); it does not change what is analysed or detected.
    The existing problem() check (decoder grey fill, blank frame) comes first and is unchanged."""
    p = problem(frame)
    if p:
        return p
    m = view_metrics(frame)
    if m["mean"] < q.dark_max_mean:
        return f"too dark (mean brightness {m['mean']:.0f} < {q.dark_max_mean:g})"
    if m["mean"] > q.bright_min_mean:
        return f"too bright (mean brightness {m['mean']:.0f} > {q.bright_min_mean:g})"
    if m["std"] < q.uniform_max_std:
        return f"mostly uniform picture (grey std {m['std']:.1f} < {q.uniform_max_std:g})"
    if m["laplacian_var"] < q.blur_min_laplacian_var:
        return f"blurred (sharpness {m['laplacian_var']:.0f} < {q.blur_min_laplacian_var:g})"
    return None
