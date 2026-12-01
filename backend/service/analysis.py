"""One video -> the four screenshot entries (one image -> one entry) of the 11-column store/day document, with no
database and no files kept. ``analyse_image`` runs the same per-picture step (``detect_picture``) as a video screenshot.

The steps and functions are the Quick Video Analysis ones, unchanged:

    media.probe -> plan.plan_fixed (10/35/65/90 %) -> extract.extract (same decoder, same nearby-frame rule)
    -> pipeline.detect_image (same engine, settings, filters, confirmation and physical-object validation)
    -> per-screenshot outcome exactly as sampling/runner.py (confirmed > 0 -> LITTER_DETECTED, else NO_LITTER;
       an unreadable screenshot -> UNREADABLE = view_blocked; a failed decode is not a camera check)
    -> garbage_export.describe + daily_csv entry fields, exactly as daily_csv.job_entries

Monitored pavement (owner brief 2026-12-01, backend/service/roi.py): one automatic pavement ROI per video, voted over
its four screenshots. The detector still sees the unchanged full frame; boxes off the pavement are excluded afterwards
(never counted or written as litter). Per screenshot:
    reliable ROI + confirmed litter on it        -> LITTER_DETECTED  (litter_detected)
    reliable ROI, nothing confirmed on it        -> NO_LITTER        (clean; candidates stay "under review")
    reliable ROI, pavement mostly covered by people / vehicles, nothing confirmed -> NEEDS_REVIEW (view_blocked)
    no / unreliable ROI                          -> NEEDS_REVIEW     (view_blocked; never clean, no full-frame fallback)
    litter only off the pavement                 -> excluded, listed in the remark, never counted
``LDM_ROI=off`` restores the earlier full-frame service exactly.

Differences on purpose: no database rows, no alerts, no annotated images or reports on disk.
All files live in the caller's temporary directory, which the caller deletes.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from backend.sampling import media as media_mod
from backend.sampling.extract import extract
from backend.sampling.plan import plan_fixed
from backend.services import daily_csv as dc
from backend.services import garbage_export as ge
from backend.service import roi as service_roi
from backend.services.pipeline import detect_image

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
OUTCOME_FOR_EXTRACT = {"unreadable": "UNREADABLE", "failed": "FAILED"}


class AnalysisError(ValueError):
    """The input cannot be analysed (HTTP 422 with this message)."""


@dataclass
class Analysis:
    video: str
    store_key: str                      # "" when the store is not registered in config/store_config.json
    cart_id: str
    store_name: str
    camera_id: str
    time_source: str
    entries: list[dict[str, Any]]
    source: dict[str, str]              # {key, etag, lastModified} of the video
    sha256: str = ""                    # of the video file (stable folder reference)
    analysed_at: str = ""
    screenshots: list[dict[str, Any]] = field(default_factory=list)
    images: dict[int, bytes] = field(default_factory=dict)     # annotated screenshots (JPEG), by index 1-4
    originals: dict[int, bytes] = field(default_factory=dict)  # the analysed screenshots as extracted (JPEG q95)
    roi: dict[str, Any] = field(default_factory=dict)          # backend/service/roi.VideoRoi.summary()
    timings_ms: dict[str, float] = field(default_factory=dict)
    kind: str = "video"                                        # "video" (4 screenshots) | "image" (1 entry)
    store_source: str = ""                                     # supplied | camera | default | unresolved

    @property
    def days(self) -> list[str]:
        return sorted({dc.day_of(e["capturedAt"]) for e in self.entries})


def time_base(video: Path, original_name: str, duration: Optional[float], recording: str,
              trust_container_time: bool) -> ge.TimeBase:
    """Recording start. ``recording`` is the supplied recording DATE (YYYY-MM-DD) or start DATE-TIME.

    A date-time is used as the operator-entered start (the existing rule: it must agree with a time found in the
    file name). A date alone needs the time of day from the file name (the NVR export name), and that date must be
    the supplied one. Nothing is invented: without a usable time the request is refused."""
    recording = (recording or "").strip()
    if not recording:
        raise AnalysisError("recording_date is required (YYYY-MM-DD, or the recording start YYYY-MM-DDTHH:MM:SS).")
    if DATE_RE.match(recording):
        try:
            want = dt.date.fromisoformat(recording)
        except ValueError:
            raise AnalysisError(f"recording_date {recording!r} is not a valid date.") from None
        try:
            tb = ge.resolve_time_base(video_path=video, original_name=original_name, duration_sec=duration,
                                      manual_start=None, trust_container_time=trust_container_time)
        except ge.ExportError as exc:
            raise AnalysisError("Only a date was given and the video's file name carries no recording time "
                                f"({ge.one_line(str(exc))}). Send recording_date as the recording start, e.g. "
                                f"{recording}T18:30:00.") from None
        got = tb.start.astimezone(dc.IST).date()
        if got != want:
            raise AnalysisError(f"recording_date {recording} contradicts the recording time in the file name "
                                f"({tb.start.isoformat()}).")
        return tb
    try:
        return ge.resolve_time_base(video_path=video, original_name=original_name, duration_sec=duration,
                                    manual_start=recording, manual_label="supplied recording start",
                                    trust_container_time=trust_container_time)
    except ge.ExportError as exc:
        raise AnalysisError(ge.one_line(str(exc))) from None


def _md5(path: Path) -> str:
    h = hashlib.md5()                                       # noqa: S324 - S3-style ETag, not a security hash
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def analyse_video(video: Path, original_name: str, recording: str, *, engine: Any, settings: Any,
                  export_settings: ge.Settings, workdir: Path, store_id: Optional[str] = None,
                  camera_id: Optional[str] = None, allowed_classes: Optional[set[str]] = None,
                  roi_store: Any = None) -> Analysis:
    t0 = time.perf_counter()
    name = Path(original_name or video.name).name
    try:
        meta, _preview = media_mod.probe(video, name)
    except media_mod.Unreadable as exc:
        raise AnalysisError(str(exc)) from None
    del _preview
    fps, frames, duration = float(meta["fps"]), int(meta["frames"]), meta.get("duration_sec")
    tb = time_base(video, name, duration, recording, getattr(export_settings, "trust_container_time", False))
    try:
        samples = plan_fixed(frames, fps)
    except ValueError as exc:
        raise AnalysisError(str(exc)) from None
    t1 = time.perf_counter()
    stem = re.sub(r"[^A-Za-z0-9_\-]", "_", Path(name).stem)[:40] or "video"
    extracted = extract(video, fps, samples, workdir / "frames", stem, adjust=True)   # adjust: fixed-position plan
    t2 = time.perf_counter()

    raw_cam = (camera_id or "").strip()
    cam = "" if raw_cam.lower() in dc.NO_CAMERA else raw_cam
    store_key, cart_id, store_name, store_source = resolve_store(export_settings, store_id, cam)
    checks: list[ge.Check] = []
    shots: list[dict[str, Any]] = []
    images: dict[int, bytes] = {}
    originals: dict[int, bytes] = {}
    pictures: dict[int, Any] = {}
    infer_ms = 0.0
    ordered = sorted(extracted, key=lambda x: x.sample.idx)
    for e in ordered:
        idx = e.sample.idx
        at = tb.start + dt.timedelta(seconds=float(e.seconds or 0.0))
        tnote = f"time source: {tb.source} ({tb.detail}) + {float(e.seconds or 0):.3f} s"
        if e.status != "saved" or e.image is None:
            outcome = OUTCOME_FOR_EXTRACT.get(e.status, "FAILED")
            shots.append({"idx": idx, "outcome": outcome, "video_time_sec": e.seconds, "error": e.error})
            if outcome == "UNREADABLE":                   # a blocked / unusable view is still a camera check
                checks.append(ge.Check(cam, at, f"s{idx}", ge.BLOCKED, [], [], reason=e.error or "", notes=[],
                                       time_note=tnote, idx=idx))
            continue
        # the app analyses the SAVED screenshot (JPEG q95, sampling/runner.py reads it back with cv2.imread); the
        # same round trip is required for identical detections
        img = cv2.imread(str(e.path)) if e.path else None
        if img is None:
            shots.append({"idx": idx, "outcome": "FAILED", "video_time_sec": e.seconds,
                          "error": "the saved screenshot could not be read back"})
            continue
        pictures[idx] = img
        originals[idx] = Path(str(e.path)).read_bytes()
        e.image = None                                    # release the decoded picture (the JPEG is re-read)
    t_roi = time.perf_counter()
    vroi = service_roi.resolve(pictures, cam, settings, roi_store)
    roi_ms = (time.perf_counter() - t_roi) * 1000
    assigned = store_key != dc.UNASSIGNED
    hud_store = store_key if assigned else (store_id or "UNKNOWN")
    for e in ordered:
        idx = e.sample.idx
        img = pictures.pop(idx, None)
        if img is None:
            continue
        at = tb.start + dt.timedelta(seconds=float(e.seconds or 0.0))
        tnote = f"time source: {tb.source} ({tb.detail}) + {float(e.seconds or 0):.3f} s"
        header = (f"Store: {hud_store}  Camera: {camera_id or 'UNKNOWN'}",
                  f"Screenshot {idx}  video time {e.seconds or 0:.1f} s")           # as sampling/runner.py
        check, shot, jpg, ms = detect_picture(
            engine, img, settings, vroi, cam=cam, idx=idx, at=at, time_note=tnote,
            filename=Path(str(e.path)).name, header=header,
            detect_kw={"source_type": "sample", "frame_idx": e.frame or 0, "video_time_sec": e.seconds},
            shot_base={"video_time_sec": e.seconds, "frame_idx": e.frame})
        checks.append(check)
        shots.append(shot)
        if jpg is not None:
            images[idx] = jpg
        infer_ms += ms
        img = None
    del extracted
    t3 = time.perf_counter()

    entries = [_entry(c, cam, dc.image_name(name, c.idx), store_name if assigned else "", name, allowed_classes)
               for c in checks]
    st = video.stat()
    source = {"key": name, "etag": _md5(video),
              "lastModified": dc.iso(dt.datetime.fromtimestamp(st.st_mtime, dc.IST))}
    return Analysis(video=name, store_key=store_key if assigned else "", cart_id=cart_id if assigned else "",
                    store_name=store_name if assigned else "", camera_id=cam, time_source=f"{tb.source} ({tb.detail})",
                    entries=entries, source=source, sha256=_sha256(video), analysed_at=dc.now_iso(),
                    screenshots=shots, images=images, originals=originals, roi=vroi.summary(),
                    store_source=store_source,
                    timings_ms={"probe": round((t1 - t0) * 1000, 1), "extract": round((t2 - t1) * 1000, 1),
                                "roi": round(roi_ms, 1), "detect": round((t3 - t2) * 1000, 1),
                                "inference": round(infer_ms, 1),
                                "total": round((time.perf_counter() - t0) * 1000, 1)})


def resolve_store(export_settings: ge.Settings, store_id: Optional[str], cam: str) -> tuple[str, str, str, str]:
    """(storeKey, cartId, storeName, how) from config/store_config.json - the same rule as daily_csv._store."""
    st, how = ge.resolve_store(export_settings.store_config, store_id, cam)
    if st is None:
        return dc.UNASSIGNED, "", "", how
    return st.key, str(st.cart_id), st.name, how


def _entry(c: ge.Check, cam: str, image_name: str, store_name: str, source_file: str,
           allowed_classes: Optional[set[str]]) -> dict[str, Any]:
    """One screenshot entry of the 11-column document (daily_csv ENTRY_FIELDS)."""
    cls_out, conf_out, remark = ge.describe(c, allowed_classes)
    return {"capturedAt": dc.iso(c.captured_at), "cameraId": cam, "imageName": image_name,
            "litterClass": cls_out, "confidenceScore": conf_out, "detectionStatus": c.status,
            "remark": remark, "storeName": store_name, "sourceFile": source_file}


def detect_picture(engine: Any, img: Any, settings: Any, vroi: service_roi.VideoRoi, *, cam: str, idx: int,
                   at: dt.datetime, time_note: str, filename: str, header: tuple[str, ...],
                   detect_kw: dict[str, Any], shot_base: dict[str, Any]
                   ) -> tuple[ge.Check, dict[str, Any], Optional[bytes], float]:
    """One analysed picture (a video screenshot or an uploaded image): the existing ``pipeline.detect_image`` (same
    engine, settings, filters, confirmation, shadow / physical-object validation, ROI filter) -> the pavement-ROI
    decision -> (camera check, screenshot block for the UI, annotated JPEG q90, inference ms)."""
    res = detect_image(engine, img, settings, None, None, None, cam or "upload", filename, None,
                       header=header, roi=vroi.ctx, **detect_kw)
    annotated = res.pop("annotated", None)
    jpg = None
    if annotated is not None:                          # the app stores annotated screenshots as JPEG q90
        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            jpg = buf.tobytes()
    del annotated
    litter = [(d["class"], float(d["confidence"])) for d in res["detections"] if d.get("status") == "confirmed"]
    review = [(d["class"], float(d["confidence"])) for d in res["detections"] if d.get("status") == "candidate"]
    block = res.get("roi") or {}
    excluded = [(x["class"], float(x["confidence"])) for x in block.get("excluded_outside") or []
                if x.get("status_before") in ("confirmed", "candidate")]
    roi_note = vroi.note()
    notes = [roi_note] if roi_note else []
    if excluded:
        k = len(excluded)
        notes.append(f"{k} object{'s' if k != 1 else ''} outside the monitored pavement excluded, not counted: "
                     f"{ge._objects(excluded)}")
    reason = ""
    if vroi.ctx is None:                               # LDM_ROI=off: the earlier full-frame service
        status = ge.LITTER if litter else ge.CLEAN
    elif not vroi.active or not vroi.reliable:         # never clean, never a full-frame fallback
        status, reason = ge.BLOCKED, ("monitored pavement not determined - needs review" if not vroi.active
                                      else "monitored pavement unreliable - needs review")
        review, litter = litter + review, []
    elif litter:
        status = ge.LITTER
    elif vroi.obstructed.get(idx, 0.0) > settings.roi.max_obstructed_frac:
        status = ge.BLOCKED
        reason = (f"monitored pavement {vroi.obstructed[idx]:.0%} covered by people / vehicles - "
                  f"needs review")
    else:
        status = ge.CLEAN
    outcome = {ge.LITTER: "LITTER_DETECTED", ge.CLEAN: "NO_LITTER"}.get(status, "NEEDS_REVIEW")
    check = ge.Check(cam, at, f"s{idx}", status, litter, review, reason=reason, notes=notes, time_note=time_note,
                     idx=idx)
    shot = {"idx": idx, "outcome": outcome, **shot_base,
            "counts": res["counts"], "validation": res.get("validation"),
            "image_size": res.get("image_size"), "error": reason or None,
            **({"roi": _frame_roi(block, vroi)} if vroi.ctx is not None else {}),
            "detections": [{k: d[k] for k in ("class", "confidence", "bbox", "status") if k in d}
                           | ({"reason": d["reason"]} if d.get("reason") else {})
                           for d in res["detections"]]}
    return check, shot, jpg, float(res.get("inference_ms") or 0)


# ============================================================================================ single image
IMAGE_EXT = (".bmp", ".jpeg", ".jpg", ".png", ".webp")          # as the earlier Image Analysis (api/deps.IMAGE_EXTS)


def capture_time(capture: str) -> tuple[dt.datetime, str]:
    """(capturedAt, remark time note) of an uploaded image from the operator-entered capture date (YYYY-MM-DD) or
    date-time (YYYY-MM-DDTHH:MM[:SS], camera-local India time). A date alone is kept as the date: the time of day is
    shown as 00:00:00 and the remark says it was not given - nothing is invented."""
    capture = (capture or "").strip()
    if not capture:
        raise AnalysisError("capture_date is required (YYYY-MM-DD, optionally with the time: YYYY-MM-DDTHH:MM).")
    if DATE_RE.match(capture):
        try:
            day = dt.date.fromisoformat(capture)
        except ValueError:
            raise AnalysisError(f"capture_date {capture!r} is not a valid date.") from None
        return (dt.datetime.combine(day, dt.time(0, 0), dc.IST),
                f"time source: supplied capture date {capture} (time of day not given)")
    try:
        at = ge.parse_manual_start(capture)
    except ge.ExportError:
        raise AnalysisError(f"capture_date {capture!r} is not a date (YYYY-MM-DD) or date-time "
                            "(YYYY-MM-DDTHH:MM).") from None
    return at, f"time source: supplied capture time {dc.iso(at)}"


def image_entry_name(original_name: str, sha256_hex: str) -> str:
    """``<image stem>_<8 hex of its SHA-256>.jpg``: two different images with the same file name stay two entries."""
    stem = re.sub(r"[^A-Za-z0-9_\-]", "_", Path(original_name or "image").stem)[:60] or "image"
    return f"{stem}_{sha256_hex[:8]}.jpg"


def analyse_image(image: Path, original_name: str, capture: str, *, engine: Any, settings: Any,
                  export_settings: ge.Settings, store_id: Optional[str] = None, camera_id: Optional[str] = None,
                  allowed_classes: Optional[set[str]] = None, roi_store: Any = None) -> Analysis:
    """One uploaded image -> ONE screenshot entry, through the same steps as a video screenshot: pavement ROI of this
    picture (backend/service/roi.py), ``detect_picture`` (existing detector, filters, shadow rejection, ROI filter),
    the same status rules and the same 11-column entry."""
    t0 = time.perf_counter()
    name = Path(original_name or image.name).name
    at, tnote = capture_time(capture)
    data = image.read_bytes()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise AnalysisError("The file could not be decoded as an image (corrupt or not an image).")
    original = data if data[:2] == b"\xff\xd8" else cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    raw_cam = (camera_id or "").strip()
    cam = "" if raw_cam.lower() in dc.NO_CAMERA else raw_cam
    store_key, cart_id, store_name, store_source = resolve_store(export_settings, store_id, cam)
    assigned = store_key != dc.UNASSIGNED
    t1 = time.perf_counter()
    vroi = service_roi.resolve({1: img}, cam, settings, roi_store)
    t2 = time.perf_counter()
    header = (f"Store: {store_key if assigned else (store_id or 'UNKNOWN')}  Camera: {camera_id or 'UNKNOWN'}",
              f"Image {name}")
    check, shot, jpg, infer_ms = detect_picture(
        engine, img, settings, vroi, cam=cam, idx=1, at=at, time_note=tnote, filename=name, header=header,
        detect_kw={"source_type": "image", "frame_idx": 0, "video_time_sec": None},
        shot_base={"video_time_sec": None, "frame_idx": None})
    del img
    t3 = time.perf_counter()
    sha = hashlib.sha256(data).hexdigest()
    entry = _entry(check, cam, image_entry_name(name, sha), store_name if assigned else "", name, allowed_classes)
    shot["captured_at"] = entry["capturedAt"]
    st = image.stat()
    source = {"key": name, "etag": hashlib.md5(data).hexdigest(),         # noqa: S324 - S3-style ETag
              "lastModified": dc.iso(dt.datetime.fromtimestamp(st.st_mtime, dc.IST))}
    return Analysis(video=name, store_key=store_key if assigned else "", cart_id=cart_id if assigned else "",
                    store_name=store_name if assigned else "", camera_id=cam, time_source=tnote[len("time source: "):],
                    entries=[entry], source=source, sha256=sha, analysed_at=dc.now_iso(), screenshots=[shot],
                    images={1: jpg} if jpg is not None else {}, originals={1: original}, roi=vroi.summary(),
                    kind="image", store_source=store_source,
                    timings_ms={"decode": round((t1 - t0) * 1000, 1), "roi": round((t2 - t1) * 1000, 1),
                                "detect": round((t3 - t2) * 1000, 1), "inference": round(infer_ms, 1),
                                "total": round((time.perf_counter() - t0) * 1000, 1)})


def _frame_roi(block: dict[str, Any], vroi: service_roi.VideoRoi) -> dict[str, Any]:
    """The screenshot's ROI block for the UI (frontend RoiBlock): region, status, excluded boxes."""
    keep = ("applied", "source", "confidence", "needs_review", "area_frac", "frame_size", "camera_id", "polygons",
            "status", "message", "warning", "notes", "remark_tags", "mode", "dropped_outside", "excluded_outside")
    out = {k: block[k] for k in keep if k in block}
    out.update(reliable=vroi.reliable, reason=vroi.reason or None)
    return out
