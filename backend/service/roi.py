"""Monitored pavement ROI of one video for the S3 analysis service (backend/service/analysis.py).

Owner brief 2026-12-01: identify the pavement automatically for every video, detect litter ONLY on it, show it on all
four screenshots, never fall back to an unrestricted full frame.

* One ROI per video, voted over its four analysed screenshots (10/35/65/90 % of the video): fixed camera -> the same
  polygons on all four; a person / vehicle in one screenshot is "unknown" there and does not cut the region.
  Segmentation: backend/services/roi_service.build_roi (ADE20K SegFormer, ``settings.roi``) with the service defaults
  below - outdoor ground classes as seeds, "floor" (how night / low-light paving is often labelled) only next to them.
* An operator-drawn region for the camera (config/camera_roi.json, source manual / sam_click, same view) wins.
* Detection (``roi.detection_mode`` "filter"): the detector sees the unchanged full frame, then every box off the
  pavement is rejected (outside_roi) - see roi_service.on_pavement / exclude_outside_roi.
* Reliability: an automatic region is reliable when its confidence >= ``roi.min_reliable_confidence`` and its area is
  within [``roi.min_area_frac``, ``roi.max_area_frac``]. No / unreliable region -> every screenshot NEEDS REVIEW
  (``view_blocked`` in the CSV), never "clean".
* ``LDM_ROI=off`` (the process-wide kill switch, also used by tests) restores the earlier full-frame service.

Nothing is written locally: the region lives in memory and in the video's S3 folder (roi.json).
"""
from __future__ import annotations

import copy
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from backend.services import roi_service as rs

log = logging.getLogger(__name__)

# service defaults for settings.roi (LDM_SETTINGS_JSON can still override any of them)
SERVICE_ROI: dict[str, Any] = {
    "enabled": True,
    "model": "segformer-b4-finetuned-ade-512-512",
    "ground_classes": ["road", "sidewalk", "path", "earth", "sand", "land", "dirt track"],
    "grow_classes": ["floor"],
    "grow_min_seed_frac": 0.10,
    "grow_max_dist_frac": 0.05,
    "fill_hole_frac": 0.05,
    "detection_mode": "filter",
    "on_failure": "skip",
    "gate_enabled": False,               # the uniform gate would skip the detector: never used with "filter"
}


def roi_disabled() -> bool:
    return os.getenv("LDM_ROI", "on").strip().lower() == "off"


@dataclass
class VideoRoi:
    """The region used for all four screenshots of one video. ``ctx`` None = ROI switched off (full frame)."""
    ctx: Optional[rs.RoiContext]
    reliable: bool = False
    reason: str = ""                                    # why it is not reliable / not determined
    obstructed: dict[int, float] = field(default_factory=dict)   # screenshot idx -> share of the region covered
    compute_ms: float = 0.0

    @property
    def active(self) -> bool:
        return self.ctx is not None and self.ctx.active

    def summary(self) -> dict[str, Any]:
        """JSON for the video's S3 folder (roi.json) and the UI. No timestamps: identical input -> identical bytes."""
        if self.ctx is None:
            return {"enabled": False}
        rec = self.ctx.record or {}
        return {"enabled": True, "applied": self.active, "reliable": self.reliable, "source": self.ctx.source,
                "reason": self.reason or None, "confidence": rec.get("confidence"), "area_frac": rec.get("area_frac"),
                "grown_share": rec.get("grown_share"), "model": rec.get("model"), "frames_used": rec.get("frames_used"),
                "frame_size": rec.get("frame_size"), "polygons": self.ctx.polygons,
                "obstructed": {str(k): round(v, 4) for k, v in sorted(self.obstructed.items())}}

    def note(self) -> str:
        """One remark part (CSV) describing the region."""
        if self.ctx is None:
            return ""
        rec = self.ctx.record or {}
        if not self.active:
            return f"monitored pavement not determined ({self.reason})"
        conf = rec.get("confidence")
        txt = (f"monitored pavement: {self.ctx.source} ROI"
               + (f", confidence {conf:.2f}" if isinstance(conf, (int, float)) else "")
               + (f", {rec['area_frac']:.0%} of the frame" if isinstance(rec.get("area_frac"), (int, float)) else ""))
        return txt + ("" if self.reliable else f", unreliable ({self.reason})")


def _context(cam: str, rec: dict[str, Any], source: str, reliable: bool, r: Any) -> rs.RoiContext:
    rec = {k: v for k, v in rec.items() if k != "approved"}     # service: needs_review = not reliable
    rec["needs_review"] = not reliable
    return rs.RoiContext(cam, rec, source, r.on_failure)


def _manual(store: Optional[rs.RoiStore], cam: str, first: np.ndarray, r: Any) -> Optional[dict[str, Any]]:
    """An operator-drawn region of this camera that still matches its view (frame signature)."""
    if store is None or not cam or cam in rs.NO_CACHE_KEYS:
        return None
    try:
        rec = store.get(cam)
    except Exception:  # noqa: BLE001 - an unreadable store never blocks the analysis
        return None
    if not rec or not rec.get("polygons") or rec.get("source") not in ("manual", "sam_click"):
        return None
    sim = rs.signature_similarity(rec.get("frame_signature"), rs.frame_signature(first))
    return copy.deepcopy(rec) if sim is None or sim >= r.signature_threshold else None


def resolve(images: dict[int, np.ndarray], camera_id: str, settings: Any,
            store: Optional[rs.RoiStore] = None) -> VideoRoi:
    """The pavement ROI of one video from its analysed screenshots (``images``: idx -> BGR, same camera)."""
    r = settings.roi
    if roi_disabled() or not r.enabled:
        return VideoRoi(None)
    t0 = time.perf_counter()
    cam = camera_id or "upload"
    frames = [images[k] for k in sorted(images)]
    if not frames:
        ctx = rs.RoiContext(cam, None, "none", r.on_failure, warning="Monitored pavement not determined: no frame")
        return VideoRoi(ctx, False, "no readable screenshot")
    manual = _manual(store, cam, frames[0], r)
    if manual is not None:
        out = VideoRoi(_context(cam, manual, manual.get("source", "manual"), True, r), True)
        out.compute_ms = round((time.perf_counter() - t0) * 1000, 1)
        return out
    try:
        res = rs.build_roi(frames, r)
    except FileNotFoundError as exc:
        why = f"segmentation model missing: {exc}"
        log.error("ROI: %s", why)
        return VideoRoi(rs.RoiContext(cam, None, "none", r.on_failure, warning=why), False, "segmentation model missing")
    except Exception as exc:  # noqa: BLE001 - a failed region means review, never a crash or a full-frame run
        log.exception("ROI computation failed")
        return VideoRoi(rs.RoiContext(cam, None, "none", r.on_failure, warning=f"ROI computation failed: {exc}"),
                        False, f"computation failed: {type(exc).__name__}")
    ms = round((time.perf_counter() - t0) * 1000, 1)
    if res.record is None:
        why = "no pavement / outdoor ground visible"
        return VideoRoi(rs.RoiContext(cam, None, "none", r.on_failure,
                                      warning=f"Monitored pavement not determined ({why})"), False, why, compute_ms=ms)
    rec = res.record
    conf, area = float(rec.get("confidence") or 0.0), float(rec.get("area_frac") or 0.0)
    problems = []
    if conf < r.min_reliable_confidence:
        problems.append(f"confidence {conf:.2f} < {r.min_reliable_confidence:.2f}")
    if not r.min_area_frac <= area <= r.max_area_frac:
        problems.append(f"area {area:.1%} outside {r.min_area_frac:.0%}-{r.max_area_frac:.0%}")
    reliable = not problems
    out = VideoRoi(_context(cam, rec, "auto", reliable, r), reliable, "; ".join(problems), compute_ms=ms)
    out.obstructed = obstruction(rec["polygons"], res.unknowns, sorted(images))
    return out


def obstruction(polygons: Sequence[dict[str, Any]], unknowns: Sequence[Optional[np.ndarray]],
                idxs: Sequence[int]) -> dict[int, float]:
    """Share of the region covered by people / vehicles in each screenshot (segmenter work resolution)."""
    out: dict[int, float] = {}
    for idx, u in zip(idxs, unknowns):
        if u is None:
            continue
        m = rs.polygons_mask(polygons, u.shape)
        n = int(m.sum())
        out[idx] = float((u & m).sum()) / n if n else 0.0
    return out
