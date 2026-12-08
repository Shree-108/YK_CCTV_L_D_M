"""Final litter validation of the S3 analysis service: which model boxes become validated litter.

Owner brief 2026-12-06 (precision improvement): only genuine litter on the store-front pavement may be reported; clean
pavement must come out clean; the user sees two outcomes only (LITTER DETECTED / NO LITTER DETECTED). Every box that
fails a rule is REJECTED with a reason (kept internally for diagnostics, never drawn, counted or written as litter).

Evidence for each rule (2026-12-06 audit, 45 real CCTV screenshots of 4 store-front cameras, ground truth marked by
eye - see docs/LDM_PRECISION_AUDIT_2026_12_06.md):

  outside_roi              box off the monitored pavement (camera polygon / automatic region)       roi_service
  frame_edge               box touching the picture border: cut tile edges and border artefacts scored up to 0.77
                           (8 false positives >= 0.45 on the audit set, no genuine litter lost)
  pavement_joint_pattern   thin sliver along tile joints: wrapper-like classes with aspect ratio > 2.0 (and score
                           < 0.70). Genuine crumpled litter on these cameras was compact (aspect 0.9-1.7); tile-joint
                           false positives were 2.1-5.8. Bottles and cups are exempt (they are elongated).
  below_threshold          not enough evidence: score < 0.55 on its own, or < 0.40 when the same object is also seen
                           at the same place in another screenshot of the video (litter is static; light reflections,
                           people and vehicles are not)
  on_person_or_vehicle     >= 40 % of the box on a person / vehicle (COCO detector, only run when a box is left)
  duplicate                second box on the same object (the model may give two classes to one object)
  camera_overlay           box mostly on the camera's burned-in text ("Camera 08", the time stamp) - overlay.py

Owner brief 2026-12-08 (night CCTV): on a LOW-QUALITY picture (dark / grey IR / low contrast / blurry, see
enhance.py) a box may be accepted at ``lowq_persistent_threshold`` (0.30) - but only when the same object is seen at
the same place in another moment of the same video (never on one picture alone). The single-picture threshold is the
same for every picture.

No colour rule exists: grey or white litter is judged like any other litter.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Optional, Sequence

import numpy as np

from backend.detection.filters import apply_filters
from backend.detection.types import CONFIRMED, REJECTED, Detection
from backend.services import roi_service as rs

# service settings layered over the defaults (app.py): the detector returns boxes down to 0.25 so a static object
# seen at 0.25-0.40 in one screenshot can support the same object in another (persistence); nothing below
# ``Rules.persistent_threshold`` is ever validated
SERVICE_CONFIDENCE = {"weak_threshold": 0.25}
# owner brief 2026-12-08: a second whole-frame pass at 1280 px (merged with the 640 px pass) on frames that are not
# tiled; frames larger than 1280 px are tiled near native resolution (engine.detect) - small litter keeps its pixels
SERVICE_INFERENCE = {"extra_image_sizes": [1280]}

# classes whose real objects are crumpled / flat pieces (compact on CCTV); bottles and cups are elongated
CRUMPLED = {"food_wrapper", "plastic_piece", "paper", "newspaper", "plastic_packaging", "plastic_bag", "cardboard",
            "other_litter"}

FRAME_EDGE, JOINT, BELOW, ON_PERSON, DUPLICATE, OVERLAY = ("frame_edge", "pavement_joint_pattern", "below_threshold",
                                                           "on_person_or_vehicle", "duplicate", "camera_overlay")
REASON_TEXT = {rs.OUTSIDE_ROI: "outside the monitored pavement", FRAME_EDGE: "at the picture border",
               JOINT: "pavement joint pattern", BELOW: "not enough evidence", ON_PERSON: "on a person or vehicle",
               DUPLICATE: "duplicate box", OVERLAY: "camera text overlay", "low_confidence": "not enough evidence", "too_small": "too small",
               "too_large": "too large", "bad_aspect_ratio": "implausible shape", "class_not_allowed": "class off",
               "class_blocked": "class off"}


@dataclass
class Rules:
    single_threshold: float = 0.55        # validated on its own
    persistent_threshold: float = 0.40    # validated when seen at the same place in another screenshot
    persist_min_conf: float = 0.25        # the other screenshot's box needs at least this score
    persist_dist_frac: float = 0.008      # same place: centres within this share of the frame width
    lowq_persistent_threshold: float = 0.30   # low-quality picture: validated when seen in another moment too
    lowq_persist_dist_frac: float = 0.015     # low-quality picture: boxes jitter more on noisy frames
    edge_frac: float = 0.003              # box within this share of the width from a border = touching it
    max_aspect_crumpled: float = 2.0
    aspect_override_conf: float = 0.70    # a very confident box is never rejected for its shape
    person_overlap: float = 0.40
    dup_iou: float = 0.30
    dup_ios: float = 0.60                 # intersection / smaller box
    people_check: bool = True

    @classmethod
    def from_env(cls) -> "Rules":
        """Defaults, optionally overridden by LDM_VALIDATION_JSON (e.g. '{"single_threshold": 0.6}')."""
        raw = json.loads(os.getenv("LDM_VALIDATION_JSON", "{}") or "{}")
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def as_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass
class Picture:
    """One analysed picture: its detections (statuses set by the rules) and what the detector did."""
    idx: int
    image: Optional[np.ndarray]
    dets: list[Detection]
    inference_ms: float = 0.0
    block: Optional[dict[str, Any]] = None     # roi_service block (polygons, excluded_outside, ...)
    people: Optional[list[list[float]]] = None
    persistent: set[int] = field(default_factory=set)   # ids of dets seen in another screenshot
    low_quality: bool = False                  # dark / grey IR / low contrast / blurry (enhance.py)
    overlays: list[tuple[int, int, int, int]] = field(default_factory=list)   # camera text rows (overlay.py)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.image.shape if self.image is not None else (0, 0, 3)

    @property
    def validated(self) -> list[Detection]:
        return sorted((d for d in self.dets if d.status == CONFIRMED), key=lambda d: -d.confidence)


def detect_candidates(engine: Any, image: np.ndarray, settings: Any, ctx: Optional[rs.RoiContext],
                      idx: int, low_quality: bool = False,
                      overlays: Optional[list[tuple[int, int, int, int]]] = None) -> Picture:
    """Model boxes of one picture with the size / aspect / class filters and the monitored-pavement filter applied.
    The detector sees the full (improved) frame (roi.detection_mode "filter"). ``overlays``: camera text rows found on
    the RAW picture (enhancement amplifies noise, which hides the text rows); None = find them on ``image``."""
    from backend.service import overlay
    dets, info, block = rs.roi_detect(engine, image, settings, ctx)
    apply_filters(dets, image.shape, settings)
    rs.exclude_outside_roi(dets, ctx, image.shape, settings.roi, block)
    return Picture(idx, image, dets, float(info.inference_ms or 0.0), block, low_quality=low_quality,
                   overlays=(overlays if overlays is not None else overlay.find(image)) if dets else [])


def _alive(p: Picture) -> list[Detection]:
    return [d for d in p.dets if d.status != REJECTED]


def _centre(b: Sequence[float]) -> tuple[float, float]:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _inter(a: Sequence[float], b: Sequence[float]) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(b: Sequence[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def shape_rules(p: Picture, r: Rules) -> None:
    """frame_edge and pavement_joint_pattern (no model or neighbour needed)."""
    from backend.service import overlay
    h, w = p.shape[:2]
    tol = r.edge_frac * w
    for d in _alive(p):
        if p.overlays and overlay.inside(d.bbox, p.overlays):
            d.reject(OVERLAY)
            continue
        x1, y1, x2, y2 = d.bbox
        if x1 <= tol or y1 <= tol or x2 >= w - tol or y2 >= h - tol:
            d.reject(FRAME_EDGE)
            continue
        bw, bh = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
        if d.cls_name in CRUMPLED and max(bw / bh, bh / bw) > r.max_aspect_crumpled and d.confidence < r.aspect_override_conf:
            d.reject(JOINT)


def mark_persistence(pictures: Sequence[Picture], r: Rules) -> None:
    """A box is persistent when another screenshot of the same video has a surviving box (score >=
    ``persist_min_conf``) at the same place. Fixed CCTV camera: the same object keeps its pixels."""
    for p in pictures:
        w = p.shape[1] or 1
        tol = (r.lowq_persist_dist_frac if p.low_quality else r.persist_dist_frac) * w
        for d in _alive(p):
            cx, cy = _centre(d.bbox)
            for q in pictures:
                if q is p:
                    continue
                if any(e.confidence >= r.persist_min_conf and abs(_centre(e.bbox)[0] - cx) <= tol
                       and abs(_centre(e.bbox)[1] - cy) <= tol for e in _alive(q)):
                    p.persistent.add(id(d))
                    break


def threshold_rule(p: Picture, r: Rules) -> None:
    for d in _alive(p):
        need = r.lowq_persistent_threshold if p.low_quality else r.persistent_threshold
        ok = d.confidence >= r.single_threshold or (d.confidence >= need and id(d) in p.persistent)
        if not ok:
            d.reject(BELOW)


def people_rule(p: Picture, r: Rules, people_fn: Optional[Callable[[np.ndarray], list[list[float]]]]) -> None:
    """Run the person / vehicle detector only when a box is still standing (saves CPU on clean pictures)."""
    left = _alive(p)
    if not left or not r.people_check or people_fn is None or p.image is None:
        return
    try:
        p.people = people_fn(p.image)
    except Exception:  # noqa: BLE001 - a failed helper model never blocks the analysis (the box stays)
        p.people = None
        return
    for d in left:
        a = _area(d.bbox)
        if a and any(_inter(d.bbox, b) / a >= r.person_overlap for b in p.people or []):
            d.reject(ON_PERSON)


def duplicate_rule(p: Picture, r: Rules) -> None:
    kept: list[Detection] = []
    for d in sorted(_alive(p), key=lambda d: -d.confidence):
        dup = False
        for k in kept:
            inter = _inter(d.bbox, k.bbox)
            union = _area(d.bbox) + _area(k.bbox) - inter
            small = min(_area(d.bbox), _area(k.bbox))
            if (union and inter / union > r.dup_iou) or (small and inter / small > r.dup_ios):
                dup = True
                break
        if dup:
            d.reject(DUPLICATE)
        else:
            kept.append(d)


def validate(pictures: Sequence[Picture], r: Optional[Rules] = None,
             people_fn: Optional[Callable[[np.ndarray], list[list[float]]]] = None) -> None:
    """Apply every rule; surviving boxes become CONFIRMED (= validated litter). ``pictures``: the screenshots of ONE
    video (persistence) or the single analysed image."""
    r = r or Rules()
    for p in pictures:
        shape_rules(p, r)
    mark_persistence(pictures, r)
    for p in pictures:
        threshold_rule(p, r)
        people_rule(p, r, people_fn)
        duplicate_rule(p, r)
        for d in _alive(p):
            d.status, d.reason = CONFIRMED, None


def people_detector(settings: Any) -> Callable[[np.ndarray], list[list[float]]]:
    """The existing COCO person / vehicle detector (roi_service.PEOPLE, models/pretrained/yolo11s.pt)."""
    weights = settings.roi.people_model
    return lambda img: rs.PEOPLE(img, weights)


def rejected_summary(p: Picture) -> dict[str, int]:
    """Internal diagnostics: rejected boxes per reason (never shown as litter)."""
    out: dict[str, int] = {}
    for d in p.dets:
        if d.status == REJECTED:
            out[d.reason or "rejected"] = out.get(d.reason or "rejected", 0) + 1
    return out
