"""Physical-object validation of detector boxes: shadows, shadow boundaries and surface patterns are not litter.

Runs on EVERY image the shared pipeline analyses (still images, the four Quick-check screenshots and every frame of
the full-video analysis), after the confidence/class/size filters and BEFORE confirmation is reported, annotated,
counted, alerted on or stored. Nothing here depends on a camera, a store, a region or fixed coordinates.

Why (root cause, see experiments/shadow_validation/REPORT.md): the detector fires on small, high-contrast surface
elements - the dark joint grooves of interlocking pavers, cracks, the bright/dark step of a shadow edge - most
strongly where a shadow edge crosses them. Such a box is not an object: it is one instance of a pattern that the
surrounding surface repeats. A physical object lying on the surface is an anomaly against that surface.

Evidence, measured at the ORIGINAL resolution around the box (never the detector's resized input):

1. Recurrence (illumination-invariant). The box patch is matched against its neighbourhood with zero-mean
   normalised cross-correlation (cv2.TM_CCOEFF_NORMED, also flipped/rotated), which is invariant to brightness
   gain and offset - a shadow falling on part of the surface does not change the score. Background (joints,
   cracks, tile edges, a straight shadow edge, printed repeats) recurs: several other places match strongly.
   An object does not.
2. Colour distinctiveness. LAB chromaticity (a*, b*) of the box core against the robust spread of the surrounding
   ring. The ring straddles whatever illumination is there (sun and shade, warm and cold light), so the bluish cast
   of a shadow is part of the reference, while a coloured wrapper stands out.
3. Illumination step (diagnostic only, names the reason). Strong bimodal luminance in the ring with matching
   chromaticity = the box sits on a shadow boundary.

Verdicts (no single cue is ever decisive; darkness, brightness, size, colour or confidence alone never reject):

* ``reject``   recurring pattern AND no colour distinctiveness. Reason ``shadow_boundary`` when an illumination step
               runs through the context, else ``surface_pattern``. Applies whatever the detector's confidence.
* ``uncertain`` weak recurrence without colour evidence: a confirmed box is kept only as a candidate (under review),
               never as confirmed litter and never silently dropped.
* ``object``   anything else - including litter inside a shadow (the shadow darkens the ring and the patch alike,
               so recurrence stays low) and dark or small objects.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from backend.detection.types import CANDIDATE, CONFIRMED, Detection

OBJECT, UNCERTAIN, REJECT = "object", "uncertain", "reject"
REASON_SHADOW = "shadow_boundary"
REASON_PATTERN = "surface_pattern"
REASON_UNCERTAIN = "insufficient_object_evidence"
SHADING_EDGE = 6       # log-L units (0-255 scale) per 3x3 step of the shading layer = an illumination boundary


@dataclass
class Verdict:
    verdict: str
    reason: Optional[str]
    repeats: int                       # other places in the context matching the patch (NCC >= threshold)
    best_match: float                  # best NCC outside the patch itself
    colour_frac: float                 # share of core pixels whose chromaticity is outside the ring's spread
    illum_step: bool
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"verdict": self.verdict, "reason": self.reason, "repeats": self.repeats,
                "best_match": round(self.best_match, 3), "colour_frac": round(self.colour_frac, 3),
                "illum_step": self.illum_step}


def _clip(v: float, lo: int, hi: int) -> int:
    return int(max(lo, min(hi, round(v))))


def _peaks(score: np.ndarray, thr: float, tw: int, th: int, limit: int = 12) -> list[float]:
    s = score.copy()
    out: list[float] = []
    for _ in range(limit):
        _, mx, _, loc = cv2.minMaxLoc(s)
        if mx < thr:
            break
        out.append(float(mx))
        x, y = loc
        s[max(0, y - th + 1):y + th, max(0, x - tw + 1):x + tw] = -1.0
    return out


def reflectance(gray: np.ndarray, patch_px: float, kernel_scale: float) -> np.ndarray:
    """Illumination removed: log intensity minus its edge-preserving median (kernel ~ kernel_scale x the patch).
    A shadow is an additive step in log intensity; the median follows such steps (it preserves edges) but drops
    anything smaller than half the kernel - objects, joints, cracks - which therefore stay in the residual."""
    lg = np.log1p(gray.astype(np.float32)) * (255.0 / np.log(256.0))
    lu = np.clip(lg, 0, 255).astype(np.uint8)
    k = int(kernel_scale * patch_px) | 1
    k = max(5, min(k, 2 * (min(gray.shape[:2]) // 2) - 1))
    if k < 5:
        return lu.astype(np.float32)
    shading = cv2.medianBlur(lu, k)
    res = lu.astype(np.float32) - shading.astype(np.float32)
    # along an illumination boundary the median cannot follow corners/curves exactly and leaves a thin artefact:
    # there the residual is unreliable and is neutralised (an object's pixels away from the boundary still count)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edge = cv2.morphologyEx(shading, cv2.MORPH_GRADIENT, se) > SHADING_EDGE
    if edge.any():
        edge = cv2.dilate(edge.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        res[edge] = 0.0
    return res


def recurrence(gray: np.ndarray, box: list[float], v: Any) -> tuple[int, float, dict[str, Any]]:
    """(repeats >= v.ncc_threshold, best NCC elsewhere, diagnostics). The patch is the box, grown to at least
    ``v.min_patch_px`` per side (tiny boxes carry too few pixels for a stable correlation) and scaled so that its
    longer side is at most ``v.max_patch_px`` (cost bound); the context is ``v.context_scale`` patch sizes around it."""
    H, W = gray.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    pw, ph = max(bw, v.min_patch_px), max(bh, v.min_patch_px)
    scale = min(1.0, v.max_patch_px / max(pw, ph))
    rad = v.context_scale * max(pw, ph)
    cx1, cy1 = _clip(cx - rad, 0, W - 1), _clip(cy - rad, 0, H - 1)
    cx2, cy2 = _clip(cx + rad, 1, W), _clip(cy + rad, 1, H)
    ctx = gray[cy1:cy2, cx1:cx2]
    if v.remove_shading:
        ctx = reflectance(ctx, max(pw, ph), v.shading_kernel_scale)
    if scale < 1.0:
        ctx = cv2.resize(ctx, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    px1 = _clip((cx - pw / 2 - cx1) * scale, 0, ctx.shape[1] - 2)
    py1 = _clip((cy - ph / 2 - cy1) * scale, 0, ctx.shape[0] - 2)
    tw = max(2, min(int(round(pw * scale)), ctx.shape[1] - px1))
    th = max(2, min(int(round(ph * scale)), ctx.shape[0] - py1))
    patch = ctx[py1:py1 + th, px1:px1 + tw]
    info = {"patch": [tw, th], "context": [ctx.shape[1], ctx.shape[0]], "patch_std": round(float(patch.std()), 2)}
    if ctx.shape[0] < 2 * th or ctx.shape[1] < 2 * tw:
        return 0, 0.0, {**info, "skipped": "context_too_small"}
    if patch.std() < (v.min_patch_std * (0.5 if v.remove_shading else 1.0)):   # featureless: NCC undefined
        return 0, 0.0, {**info, "skipped": "featureless"}
    ctxf = ctx.astype(np.float32)
    best: Optional[np.ndarray] = None
    for t in (patch, cv2.flip(patch, 1), cv2.flip(patch, 0), cv2.flip(patch, -1)):
        r = cv2.matchTemplate(ctxf, t.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        best = r if best is None else np.maximum(best, r)
    assert best is not None
    best = np.nan_to_num(best, nan=-1.0)
    # the patch itself (and the overlapping shifts around it) is not a repeat
    ex, ey = int(tw * v.self_exclusion), int(th * v.self_exclusion)
    best[max(0, py1 - ey):py1 + ey + 1, max(0, px1 - ex):px1 + ex + 1] = -1.0
    peaks = _peaks(best, v.ncc_threshold, tw, th)
    return len(peaks), float(best.max()), info


def colour_and_light(lab: np.ndarray, box: list[float], v: Any) -> tuple[float, bool, dict[str, Any]]:
    """(colour_frac, illumination step, diagnostics) - core of the box against the ring around it."""
    H, W = lab.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    sx, sy = bw * v.core_shrink, bh * v.core_shrink
    core = lab[_clip(y1 + sy, 0, H - 1):_clip(y2 - sy, 1, H), _clip(x1 + sx, 0, W - 1):_clip(x2 - sx, 1, W)]
    if core.size == 0:
        core = lab[_clip(y1, 0, H - 1):_clip(y2, 1, H), _clip(x1, 0, W - 1):_clip(x2, 1, W)]
    g = max(v.ring_min_px, v.ring_scale * max(bw, bh))
    rx1, ry1, rx2, ry2 = _clip(x1 - g, 0, W - 1), _clip(y1 - g, 0, H - 1), _clip(x2 + g, 1, W), _clip(y2 + g, 1, H)
    region = lab[ry1:ry2, rx1:rx2]
    m = np.ones(region.shape[:2], bool)
    m[_clip(y1 - ry1, 0, m.shape[0]):_clip(y2 - ry1, 0, m.shape[0]),
      _clip(x1 - rx1, 0, m.shape[1]):_clip(x2 - rx1, 0, m.shape[1])] = False
    ring = region[m].reshape(-1, 3).astype(np.float32)
    cpx = core.reshape(-1, 3).astype(np.float32)
    if len(ring) < 20 or len(cpx) == 0:
        return 0.0, False, {"skipped": "no_ring"}
    ab_med = np.median(ring[:, 1:], axis=0)
    ab_mad = np.median(np.abs(ring[:, 1:] - ab_med), axis=0) * 1.4826
    ab_scale = np.maximum(ab_mad, v.chroma_floor)
    z = np.abs(cpx[:, 1:] - ab_med) / ab_scale
    colour_frac = float(np.mean(z.max(axis=1) > v.chroma_z))
    L = ring[:, 0]
    lo, hi = np.percentile(L, 15), np.percentile(L, 85)
    step = bool(hi > 0 and (hi - lo) / max(hi, 1.0) > v.illum_step_ratio)
    # reflectance distinctiveness: core pixels outside the ring's reflectance range once illumination is removed
    # (a white wrapper in shade is still brighter than its surroundings; a joint's values occur in every joint)
    # the reference is the same wide context as the recurrence test, so it holds many instances of the surface
    pp = max(bw, bh, v.min_patch_px)
    G = v.context_scale * pp
    qx1, qy1, qx2, qy2 = _clip(x1 - G, 0, W - 1), _clip(y1 - G, 0, H - 1), _clip(x2 + G, 1, W), _clip(y2 + G, 1, H)
    refl = reflectance(lab[qy1:qy2, qx1:qx2, 0], pp, v.shading_kernel_scale)
    mq = np.ones(refl.shape[:2], bool)
    mq[_clip(y1 - qy1, 0, mq.shape[0]):_clip(y2 - qy1, 0, mq.shape[0]),
       _clip(x1 - qx1, 0, mq.shape[1]):_clip(x2 - qx1, 0, mq.shape[1])] = False
    rr = refl[mq]
    cy1_, cy2_ = _clip(y1 + sy - qy1, 0, mq.shape[0] - 1), _clip(y2 - sy - qy1, 1, mq.shape[0])
    cx1_, cx2_ = _clip(x1 + sx - qx1, 0, mq.shape[1] - 1), _clip(x2 - sx - qx1, 1, mq.shape[1])
    rc = refl[cy1_:cy2_, cx1_:cx2_].ravel()
    if rc.size == 0 or rr.size < 20:
        light_frac = 0.0
    else:
        plo, phi = np.percentile(rr, v.light_pct), np.percentile(rr, 100 - v.light_pct)
        margin = v.light_margin
        light_frac = float(np.mean((rc < plo - margin) | (rc > phi + margin)))
    return colour_frac, step, {"ring_L15_L85": [round(float(lo), 1), round(float(hi), 1)],
                               "ab_mad": [round(float(x), 2) for x in ab_mad], "light_frac": round(light_frac, 3)}


def assess(image_bgr: np.ndarray, box: list[float], v: Any,
           gray: Optional[np.ndarray] = None, lab: Optional[np.ndarray] = None) -> Verdict:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if gray is None else gray
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB) if lab is None else lab
    reps, best, rinfo = recurrence(gray, box, v)
    cfrac, step, cinfo = colour_and_light(lab, box, v)
    distinct = cfrac >= v.colour_frac or cinfo.get("light_frac", 0.0) >= v.light_frac
    if reps >= v.min_repeats and not distinct:
        return Verdict(REJECT, REASON_SHADOW if step else REASON_PATTERN, reps, best, cfrac, step, {**rinfo, **cinfo})
    if reps >= 1 and not distinct:
        return Verdict(UNCERTAIN, REASON_UNCERTAIN, reps, best, cfrac, step, {**rinfo, **cinfo})
    return Verdict(OBJECT, None, reps, best, cfrac, step, {**rinfo, **cinfo})


def validate_detections(image_bgr: np.ndarray, dets: list[Detection], settings: Any) -> list[dict[str, Any]]:
    """Apply the verdicts in place to the kept boxes (candidate / confirmed). Returns one diagnostic record per
    assessed box. ``reject`` -> status rejected with the reason; ``uncertain`` -> a confirmed box becomes a
    candidate (under review). Weak and already-rejected boxes are left as they are."""
    v = settings.validation
    if not v.enabled:
        return []
    todo = [d for d in dets if d.status in (CONFIRMED, CANDIDATE)]
    if not todo:
        return []
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    out = []
    for d in todo:
        verdict = assess(image_bgr, d.bbox, v, gray, lab)
        before = d.status
        if verdict.verdict == REJECT:
            d.reject(verdict.reason or REASON_PATTERN)
        elif verdict.verdict == UNCERTAIN and d.status == CONFIRMED:
            d.status, d.reason = CANDIDATE, REASON_UNCERTAIN
        d.validation = verdict.to_dict()
        out.append({"bbox": [round(x, 1) for x in d.bbox], "class": d.cls_name, "confidence": round(d.confidence, 4),
                    "status_before": before, "status_after": d.status, **verdict.to_dict()})
    return out
