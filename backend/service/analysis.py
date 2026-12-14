"""One video -> the four screenshot entries (one image -> one entry) of the 11-column store/day document, with no
database and no files kept. ``analyse_image`` runs the same per-picture steps (``analyse_pictures`` + ``finish_picture``) as a video screenshot.

The steps and functions are the Quick Video Analysis ones, unchanged:

    media.probe -> plan.plan_fixed (10/35/65/90 %) -> extract.extract (same decoder, same nearby-frame rule)
    -> pipeline.detect_image (same engine, settings, filters, confirmation and physical-object validation)
    -> per-screenshot outcome exactly as sampling/runner.py (confirmed > 0 -> LITTER_DETECTED, else NO_LITTER;
       an unreadable screenshot -> UNREADABLE = view_blocked; a failed decode is not a camera check)
    -> garbage_export.describe + daily_csv entry fields, exactly as daily_csv.job_entries

Owner brief 2026-12-06 (precision + binary results), per picture:
    integrity check (backend/sampling/frame_quality.integrity_problem)  -> damaged / blank: ERROR (operational)
    monitored pavement: the camera's calibrated polygon (given or recognised from the picture), else the automatic
        pavement region of backend/service/roi.py (one per video, voted over its screenshots; never the road)
    full-frame detector -> filters -> boxes off the pavement rejected -> backend/service/validation.py rules
        (frame edge, pavement-joint slivers, evidence threshold with cross-screenshot persistence, people /
        vehicles, duplicates)
    outcome: validated litter -> LITTER_DETECTED; none -> NO_LITTER_DETECTED (clean); pavement not determined /
        unreliable / mostly covered -> ERROR (operational, never "clean")
Only two detection outcomes exist for the user. Internally every rejected box keeps its reason (diagnostics).

Owner brief 2026-12-08 (detection on every image and video, night CCTV included) - supersedes the ERROR rules above:
    moments: about one per second, up to 12, the clearest readable frame of each part of the video (moments.py)
    every picture is improved before detection when it is dark / grey IR / low contrast / blurry (enhance.py);
        boxes are drawn on the improved picture, the stored original is the raw frame
    pavement not found / unreliable -> the bottom 60 % of the picture is checked (roi.py ``fallback``), never ERROR
    detector: 640 px whole frame + 1280 px whole frame (or tiles on large frames), merged
    camera text overlays are never litter (overlay.py); low-quality pictures may use a lower score only when the
        same object is seen in another moment (validation.py)
    ERROR only when the file cannot be opened or read (no decodable, undamaged picture at all)

Owner request 2026-12-10 - supersedes "a readable picture is always judged": a readable picture with nothing to judge
(lens covered, too blurred, too dark, too bright; backend/service/picture_check.py) is INVALID: an ERROR screenshot
with error_type ``invalid_image`` and the reason, CSV status view_blocked, never "no litter". Not sent to the detector.
``LDM_ROI=off`` restores full-frame detection (validation rules still apply).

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
from backend.services import daily_csv as dc
from backend.services import garbage_export as ge
from backend.service import roi as service_roi
from backend.service import annotate as ann
from backend.service import enhance
from backend.service import moments
from backend.service import overlay
from backend.service import picture_check
from backend.service import validation as val

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
OUTCOME_FOR_EXTRACT = {"unreadable": "ERROR", "failed": "ERROR"}
LITTER_OUT, CLEAN_OUT, ERROR_OUT = "LITTER_DETECTED", "NO_LITTER_DETECTED", "ERROR"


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
    images: dict[int, bytes] = field(default_factory=dict)     # annotated screenshots (JPEG), by index 1-12
    originals: dict[int, bytes] = field(default_factory=dict)  # the analysed screenshots as extracted (JPEG q95)
    roi: dict[str, Any] = field(default_factory=dict)          # backend/service/roi.VideoRoi.summary()
    timings_ms: dict[str, float] = field(default_factory=dict)
    kind: str = "video"                                        # "video" (1-12 moments) | "image" (1 entry)
    store_source: str = ""                                     # supplied | camera | default | unresolved

    @property
    def days(self) -> list[str]:
        return sorted({dc.day_of(e["capturedAt"]) for e in self.entries})


ANALYSIS_DATE_SOURCE = "analysis date"     # TimeBase.source of the auto-assigned upload date (not a recording time)


def analysis_date_note(day: dt.date, what: str = "recording") -> str:
    """The time note (-> remark column) of an entry whose capturedAt is the auto-assigned analysis date."""
    return (f"{ANALYSIS_DATE_SOURCE} {day:%d-%m-%Y} (auto-assigned at upload, Asia/Kolkata; the {what} time is "
            "unknown - capturedAt is NOT a recording timestamp)")


def time_base(video: Path, original_name: str, duration: Optional[float], recording: str,
              trust_container_time: bool, analysis_date: Optional[dt.date] = None) -> ge.TimeBase:
    """Recording start. ``recording`` is the supplied recording DATE (YYYY-MM-DD) or start DATE-TIME.

    A date-time is used as the operator-entered start (the existing rule: it must agree with a time found in the
    file name). A date alone needs the time of day from the file name (the NVR export name), and that date must be
    the supplied one.

    No ``recording`` (the upload UI sends none): a verified recording start (trusted container metadata, NVR file
    name) is used when there is one; otherwise, with ``analysis_date``, the auto-assigned analysis date at 00:00:00
    IST, marked as such (source ``analysis date``; the screenshots are not offset, so no time of day is invented).
    Without either the request is refused."""
    recording = (recording or "").strip()
    if not recording and analysis_date is not None:
        try:
            return ge.resolve_time_base(video_path=video, original_name=original_name, duration_sec=duration,
                                        manual_start=None, trust_container_time=trust_container_time)
        except ge.ExportError:
            return ge.TimeBase(dt.datetime.combine(analysis_date, dt.time(0, 0), dc.IST), ANALYSIS_DATE_SOURCE,
                               analysis_date_note(analysis_date)[len(ANALYSIS_DATE_SOURCE) + 1:])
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
                  roi_store: Any = None, analysis_date: Optional[dt.date] = None,
                  rules: Optional[val.Rules] = None) -> Analysis:
    t0 = time.perf_counter()
    name = Path(original_name or video.name).name
    try:
        meta, _preview = media_mod.probe(video, name)
    except media_mod.Unreadable as exc:
        raise AnalysisError(str(exc)) from None
    del _preview
    fps, frames, duration = float(meta["fps"]), int(meta["frames"]), meta.get("duration_sec")
    tb = time_base(video, name, duration, recording, getattr(export_settings, "trust_container_time", False),
                   analysis_date)
    dated_only = tb.source == ANALYSIS_DATE_SOURCE        # a date, not a recording start: no per-screenshot offset

    def shot_time(seconds: Optional[float]) -> dt.datetime:
        return tb.start if dated_only else tb.start + dt.timedelta(seconds=float(seconds or 0.0))

    def shot_note(seconds: Optional[float]) -> str:
        if dated_only:
            return f"time source: {tb.source} {tb.detail}; video position {float(seconds or 0):.3f} s"
        return f"time source: {tb.source} ({tb.detail}) + {float(seconds or 0):.3f} s"
    t1 = time.perf_counter()
    stem = re.sub(r"[^A-Za-z0-9_\-]", "_", Path(name).stem)[:40] or "video"
    try:
        extracted = moments.extract_moments(video, fps, frames, workdir / "frames", stem)
    except moments.Unreadable as exc:
        raise AnalysisError(str(exc)) from None
    t2 = time.perf_counter()

    raw_cam = (camera_id or "").strip()
    cam = "" if raw_cam.lower() in dc.NO_CAMERA else raw_cam
    store_key, cart_id, store_name, store_source = resolve_store(export_settings, store_id, cam)
    checks: list[ge.Check] = []
    shots: list[dict[str, Any]] = []
    images: dict[int, bytes] = {}
    originals: dict[int, bytes] = {}
    pictures: dict[int, Any] = {}
    lowq: dict[int, bool] = {}
    texts: dict[int, list] = {}
    ordered = sorted(extracted, key=lambda x: x.sample.idx)
    times: dict[int, tuple[dt.datetime, str, Any]] = {}
    for e in ordered:
        idx = e.sample.idx
        at = shot_time(e.seconds)
        tnote = shot_note(e.seconds)
        times[idx] = (at, tnote, e)
        if e.status != "saved" or e.image is None:
            err = e.error or "the screenshot could not be decoded"
            shots.append({"idx": idx, "outcome": ERROR_OUT, "error_type": "unreadable_frame",
                          "video_time_sec": e.seconds, "error": err})
            if e.status == "unreadable":                  # a blocked / unusable view is still a camera check
                checks.append(ge.Check(cam, at, f"s{idx}", ge.BLOCKED, [], [], reason=err, notes=[],
                                       time_note=tnote, idx=idx))
            continue
        # the app analyses the SAVED screenshot (JPEG q95, sampling/runner.py reads it back with cv2.imread); the
        # same round trip is required for identical detections
        img = cv2.imread(str(e.path)) if e.path else None
        if img is None:
            shots.append({"idx": idx, "outcome": ERROR_OUT, "error_type": "unreadable_frame",
                          "video_time_sec": e.seconds, "error": "the saved screenshot could not be read back"})
            continue
        originals[idx] = Path(str(e.path)).read_bytes()
        e.image = None                                    # release the decoded picture (the JPEG is re-read)
        bad = picture_check.check(img)                    # covered / blurred / too dark / too bright: not judged
        if bad is not None:
            check, shot, jpg = invalid_picture(img, bad, cam=cam, idx=idx, at=at, time_note=tnote,
                                               shot_base={"video_time_sec": e.seconds, "frame_idx": e.frame})
            checks.append(check)
            shots.append(shot)
            images[idx] = jpg
            continue
        texts[idx] = overlay.find(img)                    # camera text rows, found on the raw picture
        pictures[idx], q = enhance.enhance(img)           # moments.py already refused damaged frames
        lowq[idx] = q.low
    t_roi = time.perf_counter()
    vroi = service_roi.resolve(pictures, cam, settings, roi_store)
    roi_ms = (time.perf_counter() - t_roi) * 1000
    if vroi.camera_id and not cam:                        # camera recognised from its calibrated view
        cam = vroi.camera_id
        store_key, cart_id, store_name, store_source = resolve_store(export_settings, store_id, cam)
        for c in checks:
            c.camera_id = cam
    assigned = store_key != dc.UNASSIGNED
    results, infer_ms = analyse_pictures(engine, pictures, settings, vroi, rules, lowq, texts)
    for idx in sorted(results):
        at, tnote, e = times[idx]
        check, shot, jpg = finish_picture(results[idx], vroi, settings, cam=cam, idx=idx, at=at, time_note=tnote,
                                          caption=_caption(store_key if assigned else "", cam, e.seconds),
                                          shot_base={"video_time_sec": e.seconds, "frame_idx": e.frame})
        checks.append(check)
        shots.append(shot)
        images[idx] = jpg
    pictures.clear()
    checks.sort(key=lambda c: c.idx or 0)
    shots.sort(key=lambda x: x["idx"])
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
    """(storeKey, cartId, storeName, how) from config/store_config.json - the same rule as daily_csv._store.

    A supplied ``cart_<N>`` that the config does not list (e.g. the cart of an S3 input ``training_bot/<MM-YYYY>/<DD-MM-YYYY>/<N>/...``) is
    that cart: storeKey ``cart_<N>``, cartId ``N``, storeName "" (never invented) - not the default store."""
    st, how = ge.resolve_store(export_settings.store_config, store_id, cam)
    m = re.fullmatch(r"cart_(\d{1,9})", store_id or "")
    if m and how in ("default", "unresolved"):
        return f"cart_{int(m.group(1))}", str(int(m.group(1))), "", "cart id"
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


def _jpg(img: Any) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])      # annotated screenshots: JPEG q90
    return buf.tobytes() if ok else b""


def _caption(store: str, cam: str, seconds: Optional[float]) -> str:
    parts = [f"store {store}" if store else "", f"camera {cam}" if cam else "",
             f"video {seconds:.1f} s" if seconds is not None else ""]
    return "  ".join(p for p in parts if p)


def analyse_pictures(engine: Any, pictures: dict[int, Any], settings: Any, vroi: service_roi.VideoRoi,
                     rules: Optional[val.Rules] = None, low_quality: Optional[dict[int, bool]] = None,
                     overlays: Optional[dict[int, list]] = None) -> tuple[dict[int, val.Picture], float]:
    """Model boxes of every picture of ONE video (or one image), then the validation rules across them."""
    out: dict[int, val.Picture] = {}
    for idx in sorted(pictures):
        out[idx] = val.detect_candidates(engine, pictures[idx], settings, vroi.ctx, idx,
                                         bool((low_quality or {}).get(idx)), (overlays or {}).get(idx))
    r = rules or val.Rules.from_env()
    val.validate(list(out.values()), r, val.people_detector(settings) if r.people_check else None)
    return out, sum(p.inference_ms for p in out.values())


def finish_picture(p: val.Picture, vroi: service_roi.VideoRoi, settings: Any, *, cam: str, idx: int,
                   at: dt.datetime, time_note: str, caption: str, shot_base: dict[str, Any]
                   ) -> tuple[ge.Check, dict[str, Any], bytes]:
    """Outcome of one validated picture -> (camera check for the CSV, screenshot block for the UI, annotated JPEG)."""
    litter_dets = p.validated
    err_type, err = "", ""                     # owner brief 2026-12-08: a readable picture is always judged
    litter = [(d.cls_name, float(d.confidence)) for d in litter_dets]
    jpg = _jpg(ann.annotate(p.image, litter_dets))
    roi_note = vroi.note()
    notes = [roi_note] if roi_note else []
    if p.low_quality:
        notes.append("low-quality picture improved before detection")
    if litter:
        status, outcome = ge.LITTER, LITTER_OUT
    else:
        status, outcome = ge.CLEAN, CLEAN_OUT
    check = ge.Check(cam, at, f"s{idx}", status, litter, [], reason=err, notes=notes, time_note=time_note, idx=idx)
    h, w = p.shape[:2]
    shot = {"idx": idx, "outcome": outcome, **shot_base, "low_quality": p.low_quality,
            "counts": {"confirmed": len(litter)}, "image_size": [int(w), int(h)],
            "error": err or None, **({"error_type": err_type} if err_type else {}),
            "rejected": val.rejected_summary(p),                       # internal diagnostics only
            **({"roi": _frame_roi(p.block or {}, vroi)} if vroi.ctx is not None else {}),
            "detections": [{"class": d.cls_name, "confidence": round(float(d.confidence), 4),
                            "bbox": [round(float(v), 1) for v in d.bbox], "status": "confirmed"}
                           for d in litter_dets]}
    return check, shot, jpg


def invalid_picture(img: Any, bad: picture_check.Invalid, *, cam: str, idx: int, at: dt.datetime, time_note: str,
                    shot_base: dict[str, Any]) -> tuple[ge.Check, dict[str, Any], bytes]:
    """An INVALID picture (picture_check): ERROR screenshot + view_blocked camera check + picture tagged INVALID."""
    check = ge.Check(cam, at, f"s{idx}", ge.BLOCKED, [], [], reason=bad.error, notes=[], time_note=time_note, idx=idx)
    h, w = img.shape[:2]
    m = bad.measures
    shot = {"idx": idx, "outcome": ERROR_OUT, **shot_base, "error_type": "invalid_image", "invalid_reason": bad.code,
            "error": bad.error, "image_size": [int(w), int(h)], "counts": {"confirmed": 0}, "detections": [],
            "picture_check": {"edges": round(m.edges, 5), "sharp": round(m.sharp, 5), "coarse": round(m.coarse, 1), "mean": round(m.mean, 1)}}
    return check, shot, _jpg(ann.annotate(img, [], error=bad.error, label="INVALID IMAGE"))


# ============================================================================================ single image
IMAGE_EXT = (".bmp", ".jpeg", ".jpg", ".png", ".webp")          # as the earlier Image Analysis (api/deps.IMAGE_EXTS)


def capture_time(capture: str, analysis_date: Optional[dt.date] = None) -> tuple[dt.datetime, str]:
    """(capturedAt, remark time note) of an uploaded image from the operator-entered capture date (YYYY-MM-DD) or
    date-time (YYYY-MM-DDTHH:MM[:SS], camera-local India time). A date alone is kept as the date: the time of day is
    shown as 00:00:00 and the remark says it was not given - nothing is invented.
    No capture date (the upload UI sends none) + ``analysis_date``: the auto-assigned analysis date at 00:00:00 IST,
    with a remark saying it is the analysis date and not a recording timestamp."""
    capture = (capture or "").strip()
    if not capture and analysis_date is not None:
        return (dt.datetime.combine(analysis_date, dt.time(0, 0), dc.IST),
                "time source: " + analysis_date_note(analysis_date, "capture"))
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
                  allowed_classes: Optional[set[str]] = None, roi_store: Any = None,
                  analysis_date: Optional[dt.date] = None, rules: Optional[val.Rules] = None) -> Analysis:
    """One uploaded image -> ONE screenshot entry, through the same steps as a video screenshot: pavement ROI of this
    picture (backend/service/roi.py), the same detector, validation rules, outcomes and 11-column entry. A damaged
    or blank image is refused (HTTP 422): nothing is stored for it."""
    t0 = time.perf_counter()
    name = Path(original_name or image.name).name
    at, tnote = capture_time(capture, analysis_date)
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
    if float(img.std()) < 2.0:                 # one flat colour: nothing to read (no signal / covered lens)
        raise AnalysisError("The image cannot be analysed: it is one flat colour (no picture in it).")
    bad = picture_check.check(img)             # covered / blurred / too dark / too bright: INVALID, not judged
    if bad is not None:
        vroi = service_roi.VideoRoi(None)
        t2 = time.perf_counter()
        check, shot, jpg = invalid_picture(img, bad, cam=cam, idx=1, at=at, time_note=tnote,
                                           shot_base={"video_time_sec": None, "frame_idx": None})
        infer_ms = 0.0
    else:
        check, shot, jpg, vroi, cam, infer_ms, t2 = _judge_image(
            img, cam, at, tnote, engine=engine, settings=settings, roi_store=roi_store, rules=rules)
        if cam != raw_cam and cam:
            store_key, cart_id, store_name, store_source = resolve_store(export_settings, store_id, cam)
            assigned = store_key != dc.UNASSIGNED
    t3 = time.perf_counter()
    return _image_analysis(image, name, data, original, check, shot, jpg, vroi, cam, store_key, cart_id, store_name,
                           store_source, assigned, tnote, allowed_classes, t0, t1, t2, t3, infer_ms)


def _judge_image(img: Any, cam: str, at: dt.datetime, tnote: str, *, engine: Any, settings: Any, roi_store: Any,
                 rules: Optional[val.Rules]) -> tuple[ge.Check, dict[str, Any], bytes, Any, str, float, float]:
    """Detection on one valid image (pavement ROI, detector, validation rules)."""
    texts = overlay.find(img)                  # camera text rows, found on the raw picture
    img, q = enhance.enhance(img)
    vroi = service_roi.resolve({1: img}, cam, settings, roi_store)
    if vroi.camera_id and not cam:
        cam = vroi.camera_id
    t2 = time.perf_counter()
    results, infer_ms = analyse_pictures(engine, {1: img}, settings, vroi, rules, {1: q.low}, {1: texts})
    check, shot, jpg = finish_picture(results[1], vroi, settings, cam=cam, idx=1, at=at, time_note=tnote,
                                      caption="", shot_base={"video_time_sec": None, "frame_idx": None})
    return check, shot, jpg, vroi, cam, infer_ms, t2


def _image_analysis(image: Path, name: str, data: bytes, original: bytes, check: ge.Check, shot: dict[str, Any],
                    jpg: bytes, vroi: Any, cam: str, store_key: str, cart_id: str, store_name: str, store_source: str,
                    assigned: bool, tnote: str, allowed_classes: Optional[set[str]], t0: float, t1: float, t2: float,
                    t3: float, infer_ms: float) -> Analysis:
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
