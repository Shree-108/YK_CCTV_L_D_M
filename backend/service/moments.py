"""Which moments of a video are checked (owner brief 2026-12-08, replaces the fixed 10/35/65/90 % plan).

* About one moment per second of video, at most ``MAX_MOMENTS`` (12), at least one (a sub-second clip is one moment).
* The video is split into that many equal parts. In each part ``CANDIDATES`` frames are decoded and the clearest
  readable one is kept (sharpness and light, ``enhance.score``). A frame that is damaged (decoder grey fill, colour
  garbage, smear, blank) is never used - its part keeps another of its frames, or is dropped.
* A part whose best frame is much worse than the video's typical frame (``KEEP_SHARE`` of the median clearness:
  motion blur, a flash of darkness) is dropped as well, so the result is built from the clear moments.
* Frames are decoded in order from the start (never by seeking, see backend/sampling/extract.py): seeking returns
  grey or wrong frames on HEVC / MPEG-PS NVR exports.

Every kept moment is saved as a JPEG (q95) in ``workdir`` and returned as a backend.sampling.extract.Extracted, so the
analysis loop is unchanged. No usable frame at all -> ``Unreadable``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from backend.sampling.extract import Extracted, SequentialReader
from backend.sampling.frame_quality import integrity_problem
from backend.sampling.plan import Sample
from backend.service import enhance

MAX_MOMENTS = 12
CANDIDATES = 3
KEEP_SHARE = 0.30


class Unreadable(ValueError):
    pass


def moment_count(frames: int, fps: float) -> int:
    seconds = frames / fps if fps > 0 else 0.0
    return int(max(1, min(MAX_MOMENTS, round(seconds), frames)))


def plan(frames: int, fps: float) -> list[tuple[int, int, list[int]]]:
    """[(first frame, last frame, candidate frames)] of each part, in video order."""
    n = moment_count(frames, fps)
    parts = []
    for i in range(n):
        lo, hi = round(i * frames / n), max(round(i * frames / n), round((i + 1) * frames / n) - 1)
        cands = sorted({min(hi, lo + int((k + 0.5) * (hi - lo + 1) / CANDIDATES)) for k in range(CANDIDATES)})
        parts.append((lo, hi, cands))
    return parts


def _judge(img: np.ndarray) -> tuple[Optional[str], float]:
    """(why the frame is unusable or None, clearness score) - measured on a 640-px copy of the improved frame."""
    small = enhance._small(img)
    better, q = enhance.enhance(small)
    bad = integrity_problem(better)
    return bad, enhance.score(q)


def extract_moments(video: Path, fps: float, frames: int, workdir: Path, stem: str,
                    should_stop: Callable[[], bool] = lambda: False) -> list[Extracted]:
    workdir.mkdir(parents=True, exist_ok=True)
    parts = plan(frames, fps)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise Unreadable("This video could not be opened (unsupported codec or damaged file).")
    best: list[Optional[tuple[float, int, float, np.ndarray]]] = [None] * len(parts)   # score, frame, time, image
    reasons: list[str] = []
    try:
        reader = SequentialReader(cap, fps)
        ended = False
        for pi, (_lo, _hi, cands) in enumerate(parts):
            for f in cands:
                if ended:
                    break
                img, t, err = reader.read(f, should_stop)
                if img is None:
                    if t is None:                          # the video ends early: later parts get nothing
                        ended = True
                    reasons.append(err or "frame could not be decoded")
                    continue
                bad, sc = _judge(img)
                if bad:
                    reasons.append(bad)
                    continue
                if best[pi] is None or sc > best[pi][0]:
                    best[pi] = (sc, f, float(t or 0.0), img)
    finally:
        cap.release()
    found = [(pi, b) for pi, b in enumerate(best) if b is not None]
    if not found:
        why = reasons[0] if reasons else "no frame could be decoded"
        raise Unreadable(f"This video could not be read: no clear picture could be decoded ({why}).")
    med = float(np.median([b[0] for _pi, b in found]))
    kept = [(pi, b) for pi, b in found if b[0] >= KEEP_SHARE * med] or found
    out: list[Extracted] = []
    for idx, (pi, (_sc, f, t, img)) in enumerate(kept, start=1):
        lo, hi, _c = parts[pi]
        path = workdir / f"{stem}_{idx:02d}.jpg"
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        out.append(Extracted(Sample(idx, f, f / fps if fps else 0.0, (lo, hi)), "saved", t, path=path, image=img, frame=f))
    return out
