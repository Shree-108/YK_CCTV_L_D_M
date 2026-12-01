"""The database-free LDM backend: upload an image or a video + its date -> existing analysis -> S3. No SQLite, no
files kept.

Serves the UI's Image Analysis, Video Analysis (quick check) and Results (/checks) pages, plus the plain API:

    POST /api/images                    multipart image + capture_date (+ store_id, camera_id) -> one-screenshot job
    POST /api/v1/analyze                multipart video + recording_date (+ store_id, camera_id) -> waits, returns S3 keys
    GET  /api/v1/health                 model + ROI + S3 target + default store (deployment check; not shown in the UI)
    GET  /api/v1/reports/complete.csv   YYYY_MM_DD_complete.csv (export day, IST) from S3

Persistence (backend/service/documents.py): per analysis
``{MM-YYYY}/{DD-MM-YYYY}/{storeKey}/output_data/{analysis_id}/screenshot_0N.jpg`` (annotated: pavement ROI + validated
litter), ``original_0N.jpg`` (as analysed), ``roi.json`` + ``YYYY_MM_DD.csv``; cumulative
``{MM-YYYY}/{DD-MM-YYYY}/{storeKey}/output_data/YYYY_MM_DD_complete.csv``. A job is COMPLETED only after all of them are
in S3. Job ids: the job is created under its INPUT id (``<stem>_<sha12>``) and, once analysed, also answers to its
ANALYSIS id (``<input id>_<fingerprint10>``, the S3 folder). Image URLs use the analysis id, so they stay valid after
the temporary files are deleted and after a restart (the job is then rebuilt from its S3 folder).

Run:  python -m uvicorn backend.service.app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
import queue
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("ldm.service")
MAX_UPLOAD_MB = int(os.getenv("LDM_MAX_UPLOAD_MB", os.getenv("MAX_VIDEO_UPLOAD_MB", "2048")))
MAX_IMAGE_MB = int(os.getenv("LDM_MAX_IMAGE_MB", os.getenv("MAX_IMAGE_UPLOAD_MB", "25")))
VIDEO_EXT = [".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"]
IMAGE_EXT = [".bmp", ".jpeg", ".jpg", ".png", ".webp"]
STARTED = time.time()
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def hhmmss(sec: Optional[float]) -> str:
    s = float(sec or 0)
    return f"{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{s % 60:06.3f}"


# ============================================================================================ service state
class Service:
    def __init__(self) -> None:
        _load_env()
        from backend.core.settings import merged_settings
        from backend.detection.engine import YoloEngine
        from backend.service.documents import Target
        from backend.services import garbage_export as ge

        from backend.service.roi import SERVICE_ROI, roi_disabled
        from backend.services.roi_service import RoiStore
        # monitored pavement ROI (backend/service/roi.py): service defaults, LDM_SETTINGS_JSON overrides them
        self.settings = merged_settings({"roi": SERVICE_ROI},
                                        json.loads(os.getenv("LDM_SETTINGS_JSON", "{}") or "{}"))
        self.roi_on = not roi_disabled() and self.settings.roi.enabled
        # operator-drawn regions only (read, never written): config/camera_roi.json
        self.roi_store = RoiStore(Path(os.getenv("LDM_ROI_STORE", str(ROOT / "config/camera_roi.json"))))
        self.roi_error: Optional[str] = None
        self.roi_loaded = False
        self.weights = Path(os.getenv("LDM_MODEL_PATH", str(ROOT / "models/litter_yolo/v3_store_cctv/best.pt")))
        meta_f = self.weights.with_name("model_meta.json")
        self.model_meta = json.loads(meta_f.read_text()) if meta_f.is_file() else {}
        self.engine = YoloEngine(self.weights, self.settings, self.model_meta.get("version", self.weights.parent.name))
        self.classes = set(self.engine.class_names) or None
        store_cfg = Path(os.getenv("LDM_STORE_CONFIG", str(ROOT / "config/store_config.json")))
        self.export_settings = ge.Settings(store_cfg, Path(tempfile.gettempdir()), Path(tempfile.gettempdir()),
                                           os.getenv("LDM_TRUST_CONTAINER_TIME", "off").lower() in ("1", "on", "true"))
        self.target = Target.from_env()
        self._s3: Any = None
        self.jobs: dict[str, dict[str, Any]] = {}          # in-memory status of this process's jobs
        self.images: dict[tuple[str, int], bytes] = {}      # small cache of screenshots (also served from S3)
        self.events: list[dict[str, Any]] = []
        self.cache: dict[str, tuple[str, Any]] = {}         # S3 key -> (etag, parsed rows)
        self.lock = threading.Lock()
        self.q: "queue.Queue[str]" = queue.Queue()
        if self.roi_on:
            threading.Thread(target=self._warm_roi, name="ldm-roi-warmup", daemon=True).start()
        threading.Thread(target=self._worker, name="ldm-analysis", daemon=True).start()

    def _warm_roi(self) -> None:
        """Load the pavement segmenter once at start (a missing model is reported in health, not at first upload)."""
        from backend.services.roi_service import get_segmenter
        try:
            get_segmenter(self.settings.roi)
            self.roi_loaded = True
        except Exception as exc:  # noqa: BLE001
            self.roi_error = f"{type(exc).__name__}: {exc}"
            log.error("pavement ROI model not available: %s - every screenshot will need review", exc)

    def s3(self) -> Any:
        if self._s3 is None:
            from backend.service.documents import client
            self._s3 = client(self.target)
        return self._s3

    def event(self, level: str, message: str) -> None:
        self.events.insert(0, {"id": len(self.events) + 1, "ts": _now(), "level": level, "source": "analysis",
                               "camera_id": None, "message": message})
        del self.events[200:]

    # ---------------------------------------------------------------- analysis worker
    def submit(self, path: Path, tmp: Path, name: str, sha: str, recording: str, store_id: Optional[str],
               camera_id: Optional[str], kind: str = "video") -> dict[str, Any]:
        from backend.service.documents import input_ref
        ref = input_ref(name, sha)
        with self.lock:
            cur = self.jobs.get(ref)
            if cur and cur["state"] in ("queued", "running"):
                shutil.rmtree(tmp, ignore_errors=True)
                return {**cur, "duplicate_of_active": True}
            job = {"id": ref, "mode": "auto", "kind": kind, "state": "queued", "stage": "received",
                   "created_at": _now(), "video_name": name, "store_id": store_id, "camera_id": camera_id,
                   "recording": recording, "media": None, "error": None, "frames": [], "entries": [], "s3": None,
                   "analysis_id": None, "_path": str(path), "_tmp": str(tmp), "_sha": sha}
            self.jobs[ref] = job
        self.q.put(ref)
        return {**job, "duplicate_of_active": False}

    def _worker(self) -> None:
        while True:
            ref = self.q.get()
            try:
                self._run(ref)
            except Exception:  # noqa: BLE001
                log.exception("analysis %s crashed", ref)

    def _run(self, ref: str) -> None:
        from backend.sampling import media as media_mod
        from backend.service.analysis import AnalysisError, analyse_image, analyse_video
        from backend.service.documents import DocumentError, analysis_ref, fingerprint, persist_analysis
        job = self.jobs[ref]
        tmp = Path(job["_tmp"])
        t0 = time.perf_counter()
        aid: Optional[str] = None
        try:
            if job["state"] == "cancelled":
                return
            job.update(state="running", stage="analysing", started_at=_now())
            path = Path(job["_path"])
            if job.get("kind") == "image":
                a = analyse_image(path, job["video_name"], job["recording"], engine=self.engine,
                                  settings=self.settings, export_settings=self.export_settings,
                                  store_id=job["store_id"], camera_id=job["camera_id"],
                                  allowed_classes=self.classes, roi_store=self.roi_store)
            else:
                try:
                    meta, _ = media_mod.probe(path, job["video_name"])
                    job["media"] = {k: meta.get(k) for k in ("width", "height", "fps", "frames", "duration_sec")}
                except Exception:  # noqa: BLE001
                    pass
                a = analyse_video(path, job["video_name"], job["recording"], engine=self.engine,
                                  settings=self.settings, export_settings=self.export_settings, workdir=tmp,
                                  store_id=job["store_id"], camera_id=job["camera_id"],
                                  allowed_classes=self.classes, roi_store=self.roi_store)
            if not a.entries:
                raise AnalysisError(f"No screenshot of this {job.get('kind', 'video')} could be analysed; "
                                    "nothing was stored.")
            roi = a.roi if a.roi.get("enabled") else None
            # the analysis' own identity (= its S3 folder): a retry with the same results reuses the folder and
            # completes it, a reanalysis with changed results gets a new one (documents.fingerprint)
            aid = analysis_ref(ref, fingerprint(entries=a.entries, store=(a.store_key, a.cart_id, a.store_name),
                                                screenshots=a.images, originals=a.originals, roi=roi))
            job.update(stage="generating_csv", entries=a.entries, store=_store(a), time_source=a.time_source,
                       roi=a.roi, timings_ms=a.timings_ms, analysis_id=aid, store_id=a.store_key or job["store_id"])
            job["frames"] = [_frame(aid, s, a.images.get(s["idx"]), s["idx"] in a.originals) for s in a.screenshots]
            for idx, jpg in a.images.items():
                self.images[(aid, idx)] = jpg
            for idx, jpg in a.originals.items():
                self.images[(aid, -idx)] = jpg                  # originals under negative indexes
            with self.lock:
                self.jobs[aid] = job                            # the job also answers to its analysis id
            res = persist_analysis(self.s3(), self.target, ref=aid, store_key=a.store_key, cart_id=a.cart_id,
                                   store_name=a.store_name, entries=a.entries, source=a.source,
                                   screenshots=a.images, analysed_at=a.analysed_at, originals=a.originals, roi=roi)
            job.update(state="done", stage="completed", finished_at=_now(), s3=res,
                       duration_sec=round(time.perf_counter() - t0, 1))
            comp = res["complete"]
            what = (f"{comp['added']} entries added, {comp['replaced']} replaced in"
                    if comp["added"] or comp["replaced"] else "already stored (duplicate submission, nothing added) in")
            self.event("info", f"{job['video_name']}: {what} s3://{self.target.bucket}/{res['folder']}; "
                               f"complete CSV {comp['totalEntries']} entries")
        except AnalysisError as exc:
            job.update(state="failed", stage="validating", error=str(exc), finished_at=_now())
            self.event("warning", f"{job['video_name']}: {exc}")
        except DocumentError as exc:
            job.update(state="failed", stage="generating_csv", error=f"S3: {exc}", finished_at=_now())
            self.event("error", f"{job['video_name']}: S3 {exc}")
        except Exception as exc:  # noqa: BLE001 - credentials / network: never reported as stored
            log.exception("analysis %s failed", ref)
            job.update(state="failed", stage="generating_csv", finished_at=_now(),
                       error=f"{type(exc).__name__}: the results were not stored in S3 (check AWS credentials, "
                             "permissions and connectivity), retry the upload")
            self.event("error", f"{job['video_name']}: {type(exc).__name__}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            for k in [k for k in self.images if k[0] == aid and job["state"] != "done"]:
                self.images.pop(k, None)
            while len(self.images) > 64:                   # bounded RAM: S3 is the source afterwards
                self.images.pop(next(iter(self.images)))

    # ---------------------------------------------------------------- S3 reads
    def rows(self, key: str, etag: Optional[str] = None) -> list[dict[str, Any]]:
        from backend.core import s3 as s3core
        from backend.service.documents import parse
        hit = self.cache.get(key)
        if hit and etag and hit[0] == etag:
            return hit[1]
        text, tag = s3core.read_text(self.s3(), self.target.bucket, key)
        rows = parse(text, key)
        self.cache[key] = (tag or "", rows)
        return rows

    def individual(self) -> list[tuple[str, str, list[dict[str, Any]]]]:
        """[(analysis_id, key, rows)] of every per-analysis CSV under the prefix (ETag-cached)."""
        from backend.service.documents import parse_individual_key
        out = []
        token = None
        while True:
            kw: dict[str, Any] = {"Bucket": self.target.bucket, "Prefix": self.target.prefix}
            if token:
                kw["ContinuationToken"] = token
            r = self.s3().list_objects_v2(**kw)
            for o in r.get("Contents", []):
                p = parse_individual_key(self.target, o["Key"])
                if p:
                    out.append((p["ref"], o["Key"], self.rows(o["Key"], o.get("ETag"))))
            if not r.get("IsTruncated"):
                return out
            token = r.get("NextContinuationToken")

    def job(self, ref: str) -> Optional[dict[str, Any]]:
        """A job of this process, else rebuilt from S3 (after a restart): ``ref`` = an analysis id (its folder) or
        an input id (then the latest analysis of that input)."""
        if ref in self.jobs:
            return self.jobs[ref]
        hits = [(rows[0]["createdAt"] if rows else "", key, r, rows) for r, key, rows in self.individual()
                if r == ref or (r.startswith(ref + "_") and re.fullmatch(r"[0-9a-f]{10}", r[len(ref) + 1:]))]
        if not hits:
            return None
        _, key, aid, rows = max(hits, key=lambda h: (h[0], h[1]))
        entries = [e for row in rows for e in row["entries"]]
        folder = key.rsplit("/", 1)[0] + "/"
        roi = self._roi_json(folder)
        image = bool(entries) and Path(entries[0]["sourceFile"]).suffix.lower() in IMAGE_EXT
        frames = [_frame(aid, _shot_from_entry(e, roi), None, True) for e in entries]
        return {"id": ref, "analysis_id": aid, "mode": "auto", "kind": "image" if image else "video",
                "state": "done", "stage": "completed",
                "created_at": rows[0]["createdAt"] if rows else None, "video_name": entries[0]["sourceFile"]
                if entries else ref, "store_id": rows[0]["storeKey"] or None if rows else None,
                "camera_id": entries[0]["cameraId"] or None if entries else None, "media": None, "error": None,
                "frames": frames, "entries": entries, "roi": roi,
                "store": {"storeKey": rows[0]["storeKey"] if rows else ""},
                "s3": {"folder": folder, "individual_csv": key,
                       "screenshots": [f"{folder}screenshot_{f['idx']:02d}.jpg" for f in frames]}}

    def _roi_json(self, folder: str) -> Optional[dict[str, Any]]:
        from backend.core import s3 as s3core
        from backend.service.documents import ROI_JSON
        try:
            text, _ = s3core.read_text(self.s3(), self.target.bucket, folder + ROI_JSON)
            return json.loads(text) if text else None
        except Exception:  # noqa: BLE001 - analyses stored before the ROI restoration have none
            return None

    def screenshot(self, ref: str, idx: int, original: bool = False) -> Optional[bytes]:
        """The annotated (or, ``original``, the as-analysed) screenshot: memory cache, else the video's S3 folder."""
        from backend.core import s3 as s3core
        from backend.service.documents import ORIGINAL, SCREENSHOT
        key = (ref, -idx if original else idx)
        if key in self.images:
            return self.images[key]
        job = self.job(ref)
        if not job or not job.get("s3"):
            return None
        name = (ORIGINAL if original else SCREENSHOT).format(idx)
        try:
            r = self.s3().get_object(Bucket=self.target.bucket, Key=f"{job['s3']['folder']}{name}")
        except Exception as exc:  # noqa: BLE001
            if s3core._is_missing(exc):
                return None
            raise
        return r["Body"].read()

    def s3_status(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            self.s3().list_objects_v2(Bucket=self.target.bucket, Prefix=self.target.prefix, MaxKeys=1)
            return {"ok": True, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": type(exc).__name__}


ANALYSED = ("LITTER_DETECTED", "NO_LITTER", "NEEDS_REVIEW")       # screenshots with images


def _roi_health(s: Any) -> dict[str, Any]:
    r = s.settings.roi
    return {"enabled": s.roi_on, "model": r.model, "loaded": s.roi_loaded, "error": s.roi_error,
            "mode": r.detection_mode, "on_failure": r.on_failure}


def _store(a: Any) -> dict[str, Any]:
    return {"storeKey": a.store_key, "cartId": a.cart_id, "storeName": a.store_name, "registered": bool(a.store_key)}


def _frame(ref: str, s: dict[str, Any], jpg: Optional[bytes], original: bool = False) -> dict[str, Any]:
    """One screenshot in the shape the Video Analysis page reads (frontend/api/sampledTypes.ts SampledFrame).
    ``original``: the as-analysed screenshot is available (memory or S3 original_0N.jpg)."""
    base = f"/api/sampled/jobs/{ref}/frames/{s['idx']}"
    ok = s.get("outcome") in ANALYSED
    dets = s.get("detections") or []
    return {"idx": s["idx"], "frame_idx": s.get("frame_idx"), "video_time_sec": s.get("video_time_sec"),
            "video_timestamp": hhmmss(s.get("video_time_sec")), "recording_timestamp": s.get("captured_at"),
            "status": "saved" if ok else "failed", "outcome": s.get("outcome"), "error": s.get("error"),
            "sampling_note": None, "detections": dets,
            "counts": s.get("counts") or {"confirmed": sum(d.get("status") == "confirmed" for d in dets)},
            "detection_count": sum(d.get("status") == "confirmed" for d in dets),
            "original_url": f"{base}/original.jpg" if ok and original else None,
            "download_original_url": f"{base}/original.jpg?download=1" if ok and original else None,
            "annotated_url": f"{base}/annotated.jpg" if ok else None,
            "download_annotated_url": f"{base}/annotated.jpg?download=1" if ok else None,
            "image_size": s.get("image_size"), "roi": s.get("roi")}


def _idx(e: dict[str, Any]) -> int:
    """Screenshot number of an entry: ``<video>_s<n>.jpg`` -> n; an analysed image (``<stem>_<sha8>.jpg``) -> 1."""
    if Path(e.get("sourceFile") or "").suffix.lower() in IMAGE_EXT:
        return 1
    m = re.search(r"_s(\d+)\.jpg$", e["imageName"])
    return int(m.group(1)) if m else 1


def _shot_from_entry(e: dict[str, Any], roi: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """A screenshot rebuilt from its CSV entry (after a restart; the boxes themselves are in the image) and the
    video's roi.json (absent for analyses stored before the ROI restoration)."""
    status = e["detectionStatus"]
    dets = ([{"class": e["litterClass"], "confidence": float(e["confidenceScore"] or 0) / 100, "status": "confirmed"}]
            if status == "litter_detected" and e.get("litterClass") else [])
    review = status == "view_blocked" and "needs review" in (e.get("remark") or "")
    out = {"idx": _idx(e), "captured_at": e["capturedAt"], "detections": dets,
           "outcome": {"litter_detected": "LITTER_DETECTED", "clean": "NO_LITTER"}.get(
               status, "NEEDS_REVIEW" if review else "UNREADABLE")}
    if roi and roi.get("enabled"):
        size = roi.get("frame_size")
        out["image_size"] = size
        out["roi"] = {"applied": bool(roi.get("applied")), "source": roi.get("source"),
                      "confidence": roi.get("confidence"), "area_frac": roi.get("area_frac"),
                      "needs_review": not roi.get("reliable"), "reliable": roi.get("reliable"),
                      "reason": roi.get("reason"), "polygons": roi.get("polygons") or [], "frame_size": size}
    return out


def lifecycle(job: dict[str, Any]) -> str:
    state, stage = job.get("state"), job.get("stage")
    return {"done": "COMPLETED", "cancelled": "CANCELLED", "failed": "FAILED", "queued": "QUEUED"}.get(
        state, {"analysing": "RUNNING_DETECTION", "generating_csv": "GENERATING_REPORT"}.get(stage, "PROCESSING"))


def public_job(job: dict[str, Any]) -> dict[str, Any]:
    done = job["state"] == "done"
    frames = job.get("frames") or []
    confirmed = sum(f["counts"].get("confirmed", 0) for f in frames)
    review = sum(1 for f in frames for d in f["detections"] if d.get("status") == "candidate")
    ok = [f for f in frames if f["status"] == "saved"]
    rid = job["id"]
    out = {k: v for k, v in job.items() if not k.startswith("_") and k not in ("entries", "recording")}
    out.update(lifecycle=lifecycle(job), frames=frames, identity=None, standard_outputs=None, csv_url=None,
               reports={"detection_csv": f"/api/detect/video/{rid}/report?format=document",
                        "summary_csv": f"/api/detect/video/{rid}/report?format=document",
                        "summary_json": f"/api/sampled/jobs/{rid}/summary.json"} if done else None,
               summary={"overall_analysis_status": ("LITTER_OBSERVED" if confirmed else "NEEDS_REVIEW"
                                                    if any(f.get("outcome") == "NEEDS_REVIEW" for f in frames)
                                                    else "NO_LITTER_OBSERVED")
                        if done else "FAILED" if job["state"] == "failed" else "",
                        "total_objects_detected": confirmed, "unique_objects_estimated": confirmed,
                        "total_high_severity": 0, "total_medium_severity": 0, "total_low_severity": 0,
                        "screenshots_analysed": len(ok),
                        "screenshots_planned": 1 if job.get("kind") == "image" else 4,
                        "possible_litter_objects": review, "review_required": "TRUE" if review else "FALSE",
                        "sampling_adjustments": 0, "alerts_created": 0,
                        "processing_duration_seconds": job.get("duration_sec", ""),
                        "note": (f"Stored in S3: {job['s3']['folder']}" if job.get("s3") else "")} if frames else None)
    return out


_service: Optional[Service] = None


def service() -> Service:
    global _service
    if _service is None:
        _service = Service()
    return _service


async def _save_upload(video: UploadFile, exts: list[str] = VIDEO_EXT, max_mb: int = MAX_UPLOAD_MB,
                       what: str = "video") -> tuple[Path, Path, str, str]:
    """(path, temp dir, file name, sha256) - streamed to an isolated temporary directory."""
    import hashlib
    name = Path(video.filename or f"{what}{exts[0]}").name
    if Path(name).suffix.lower() not in exts:
        raise HTTPException(422, f"Unsupported file type {Path(name).suffix!r}; send one of {exts}.")
    tmp = Path(tempfile.mkdtemp(prefix="ldm_job_"))
    path = tmp / "input" / name
    path.parent.mkdir()
    h, size = hashlib.sha256(), 0
    try:
        with open(path, "wb") as f:
            while chunk := await video.read(1 << 20):
                size += len(chunk)
                if size > max_mb * (1 << 20):
                    raise HTTPException(413, f"The {what} is larger than {max_mb} MB.")
                h.update(chunk)
                f.write(chunk)
        if size == 0:
            raise HTTPException(422, f"The uploaded {what} is empty.")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return path, tmp, name, h.hexdigest()


def _recording(recording: Optional[str], name: str) -> str:
    """The supplied recording date/start; without one, the date in the NVR file name (YYYYMMDD_...)."""
    if recording and recording.strip():
        return recording.strip()
    m = re.match(r"^(\d{4})(\d{2})(\d{2})_", name)
    if not m:
        raise HTTPException(422, "Enter the recording date (Recording start) - the file name carries none.")
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"


# ============================================================================================ app
def create_app() -> FastAPI:
    app = FastAPI(title="LDM litter analysis (S3)", docs_url=None, redoc_url=None)
    origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3010").split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"],
                       expose_headers=["Content-Disposition", "X-Report-Entries", "X-Report-Missing"])

    @app.on_event("startup")
    def _startup() -> None:
        service()

    # ---------------------------------------------------------------- health
    def _health() -> dict[str, Any]:
        s = service()
        e = s.engine
        lim = {"max_video_mb": MAX_UPLOAD_MB, "video_extensions": VIDEO_EXT, "max_image_mb": MAX_IMAGE_MB,
               "image_extensions": IMAGE_EXT}
        extra: dict[str, Any] = {}
        try:
            import psutil
            from backend.detection.engine import hardware_profile
            extra = {"hardware": hardware_profile(), "system": {"cpu_percent": psutil.cpu_percent(interval=None),
                                                                "memory_percent": psutil.virtual_memory().percent}}
        except Exception:  # noqa: BLE001 - optional panel
            pass
        return {**extra, "status": "ok", "time": _now(), "uptime_sec": round(time.time() - STARTED, 1),
                "model": {"version": e.version, "path": str(s.weights), "device": "cpu", "classes": e.class_names,
                          "train_imgsz": s.model_meta.get("imgsz")},
                "model_error": None, "cameras": {"configured": 0, "running": 0, "online": 0}, "notifications": [],
                "limits": lim, "persistence": {"kind": "s3", "bucket": s.target.bucket, "region": s.target.region,
                                               "prefix": s.target.prefix}, "database": None}

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return _health()

    @app.get("/api/v1/health")
    def health_v1() -> dict[str, Any]:
        s = service()
        from backend.services import garbage_export as ge
        st, _how = ge.resolve_store(s.export_settings.store_config, None, None)
        return {"status": "ok", "model": s.engine.version, "classes": len(s.engine.class_names),
                "validation": s.settings.validation.enabled, "roi": _roi_health(s),
                "s3": {"bucket": s.target.bucket, "region": s.target.region, "prefix": s.target.prefix},
                "default_store": {"storeKey": st.key, "cartId": st.cart_id} if st else None, "database": None}

    @app.get("/api/system/health")
    def system_health() -> dict[str, Any]:
        s = service()
        st = s.s3_status()
        comps = [{"component": "backend", "status": "operational", "detail": "database-free S3 backend",
                  "checked_at": _now()},
                 {"component": "inference", "status": "operational",
                  "detail": f"{s.engine.version} ({len(s.engine.class_names)} classes) on CPU", "checked_at": _now()},
                 {"component": "pavement_roi", "checked_at": _now(),
                  "status": ("operational" if s.roi_loaded else "offline" if s.roi_error else "degraded")
                  if s.roi_on else "degraded",
                  "detail": (f"automatic pavement ROI ({s.settings.roi.model})" if s.roi_loaded
                             else f"pavement ROI model not available ({s.roi_error}): screenshots need review"
                             if s.roi_error else "pavement ROI model loading" if s.roi_on
                             else "pavement ROI switched off (LDM_ROI=off): full-frame detection")},
                 {"component": "storage", "status": "operational" if st["ok"] else "offline",
                  "detail": (f"Amazon S3 s3://{s.target.bucket}/{s.target.prefix} ({s.target.region}) reachable"
                             if st["ok"] else f"Amazon S3 not reachable ({st.get('error')}): analyses cannot be "
                                              "stored"), "checked_at": _now(),
                  **({"latency_ms": st["latency_ms"]} if st["ok"] else {})}]
        try:
            import psutil
            comps += [{"component": "cpu", "status": "operational", "detail": "CPU",
                       "percent": psutil.cpu_percent(interval=None), "checked_at": _now()},
                      {"component": "memory", "status": "operational", "detail": "RAM",
                       "percent": psutil.virtual_memory().percent, "checked_at": _now()}]
        except ImportError:
            pass
        return {"overall": "operational" if st["ok"] else "offline", "checked_at": _now(), "components": comps}

    # ---------------------------------------------------------------- shell stubs (features not in this app)
    @app.get("/api/events")
    def events(limit: int = 100) -> dict[str, Any]:
        return {"events": service().events[:limit]}

    @app.get("/api/alerts")
    def alerts() -> dict[str, Any]:
        return {"alerts": [], "total": 0}

    @app.get("/api/cameras")
    def cameras() -> dict[str, Any]:
        return {"cameras": []}

    @app.get("/api/stores")
    def stores() -> dict[str, Any]:
        return {"stores": []}

    @app.get("/api/hard-examples")
    def hard_examples() -> dict[str, Any]:
        return {"items": [], "total": 0, "counts": []}

    @app.get("/api/search")
    def search(q: str = "") -> dict[str, Any]:
        return {"cameras": [], "alerts": [], "models": [], "experiments": [], "datasets": []}

    @app.get("/api/stream")
    async def stream(request: Request) -> StreamingResponse:
        async def gen():
            while not await request.is_disconnected():
                yield f"event: summary\ndata: {json.dumps({'cameras': [], 'ts': _now()})}\n\n"
                await asyncio.sleep(15)
        return StreamingResponse(gen(), media_type="text/event-stream")

    # ---------------------------------------------------------------- video analysis
    @app.post("/api/sampled/media", status_code=201)
    async def upload(response: Response, file: UploadFile = File(...), auto_analyze: bool = Form(True),
                     store_id: Optional[str] = Form(None, max_length=64),
                     camera_id: Optional[str] = Form(None, max_length=40),
                     recording_start: Optional[str] = Form(None, max_length=40)) -> dict[str, Any]:
        s = service()
        path, tmp, name, sha = await _save_upload(file)
        try:
            recording = _recording(recording_start, name)
        except HTTPException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        job = await asyncio.to_thread(s.submit, path, tmp, name, sha, recording, store_id or None, camera_id or None)
        if job["duplicate_of_active"]:
            response.status_code = 200
        return {"id": job["id"], "filename": name, "job_id": job["id"], "job_state": job["state"],
                "duplicate_of_active": job["duplicate_of_active"], "previously_received": []}

    # ---------------------------------------------------------------- image analysis
    @app.post("/api/images", status_code=201)
    async def upload_image(response: Response, file: UploadFile = File(...),
                           capture_date: str = Form(..., max_length=40),
                           store_id: Optional[str] = Form(None, max_length=64),
                           camera_id: Optional[str] = Form(None, max_length=40)) -> dict[str, Any]:
        """One image + its capture date (YYYY-MM-DD or YYYY-MM-DDTHH:MM[:SS]) -> a one-screenshot job; poll it at
        /api/sampled/jobs/{job_id} like a video analysis."""
        from backend.service.analysis import AnalysisError, capture_time
        try:
            capture_time(capture_date)                    # refuse a bad date before the upload is kept
        except AnalysisError as exc:
            raise HTTPException(422, str(exc)) from None
        s = service()
        path, tmp, name, sha = await _save_upload(file, IMAGE_EXT, MAX_IMAGE_MB, "image")
        job = await asyncio.to_thread(s.submit, path, tmp, name, sha, capture_date.strip(), store_id or None,
                                      camera_id or None, "image")
        if job["duplicate_of_active"]:
            response.status_code = 200
        return {"id": job["id"], "filename": name, "job_id": job["id"], "job_state": job["state"],
                "duplicate_of_active": job["duplicate_of_active"], "previously_received": []}

    @app.get("/api/sampled/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        j = service().job(job_id)
        if j is None:
            raise HTTPException(404, "Analysis not found")
        return public_job(j)

    @app.post("/api/sampled/jobs/{job_id}/cancel")
    def cancel(job_id: str) -> dict[str, Any]:
        j = service().jobs.get(job_id)
        if j is None:
            raise HTTPException(404, "Analysis not found")
        if j["state"] == "queued":
            j.update(state="cancelled", stage="cancelled", finished_at=_now())
        return {"job_id": job_id, "state": j["state"]}

    @app.get("/api/sampled/jobs/{job_id}/frames/{idx}/annotated.jpg")
    def screenshot(job_id: str, idx: int, download: bool = False) -> Response:
        if not 1 <= idx <= 4:
            raise HTTPException(404, "Not found")
        jpg = service().screenshot(job_id, idx)
        if jpg is None:
            raise HTTPException(404, "Screenshot not found")
        headers = {"Content-Disposition": f'attachment; filename="screenshot_{idx:02d}.jpg"'} if download else {}
        return Response(jpg, media_type="image/jpeg", headers=headers)

    @app.get("/api/sampled/jobs/{job_id}/frames/{idx}/original.jpg")
    def original(job_id: str, idx: int, download: bool = False) -> Response:
        if not 1 <= idx <= 4:
            raise HTTPException(404, "no such screenshot")
        jpg = service().screenshot(job_id, idx, original=True)
        if jpg is None:
            raise HTTPException(404, "original screenshot not stored (analysed before originals were kept)")
        headers = {"Content-Disposition": f'attachment; filename="original_{idx:02d}.jpg"'} if download else {}
        return Response(jpg, media_type="image/jpeg", headers=headers)

    @app.get("/api/sampled/jobs/{job_id}/summary.json")
    def summary_json(job_id: str) -> Response:
        j = service().job(job_id)
        if j is None:
            raise HTTPException(404, "Analysis not found")
        pj = public_job(j)
        body = json.dumps({"summary": pj["summary"], "frames": pj["frames"], "s3": j.get("s3")}, indent=1)
        return Response(body, media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{job_id}_summary.json"'})

    @app.get("/api/sampled/reports/overview")
    def overview() -> dict[str, Any]:
        return {}

    @app.get("/api/detect/video/{job_id}/report")
    def video_report(job_id: str, format: str = "table", per_object: bool = False) -> Any:
        from backend.core import s3 as s3core
        s = service()
        j = s.job(job_id)
        if j is None:
            raise HTTPException(404, "Analysis not found")
        if j["state"] != "done":
            raise HTTPException(409, "The analysis has not completed yet")
        if format == "document":
            key = j["s3"]["individual_csv"]
            text, _ = s3core.read_text(s.s3(), s.target.bucket, key)
            if text is None:
                raise HTTPException(404, "The individual CSV is not in S3")
            n = sum(len(r["entries"]) for r in s.rows(key))
            return Response(text.encode("utf-8"), media_type="text/csv; charset=utf-8",
                            headers={"Content-Disposition": f'attachment; filename="{key.rsplit("/", 1)[-1]}"',
                                     "X-Report-Entries": str(n)})
        rows = [_dash_row(job_id, e, j) for e in j["entries"]]
        if per_object:
            rows = [r | {"row_kind": "object"} for r in rows]
        summ = {k: sum(1 for r in rows if r["detection_status"] == k) for k in ("litter_detected", "clean",
                                                                                 "view_blocked")}
        return {"total": len(rows), "rows": rows, "summary": summ, "columns": list(rows[0]) if rows else []}

    # ---------------------------------------------------------------- results
    @app.get("/api/results/checks")
    def checks(store: Optional[str] = None, camera: Optional[str] = None, status: Optional[str] = None,
               litter_class: Optional[str] = None, min_confidence: Optional[float] = Query(None, ge=0, le=100),
               date_from: Optional[str] = None, date_to: Optional[str] = None, job_id: Optional[str] = None,
               limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)) -> dict[str, Any]:
        s = service()
        try:
            data = s.individual()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, f"Reading results from S3 failed ({type(exc).__name__}).") from None
        # one row per screenshot entry; a reanalysed input counts once - the latest analysis wins, exactly as in the
        # complete CSV (documents.merge_analysis); earlier analyses stay untouched in their own S3 folders
        latest: dict[tuple[str, str, str], tuple[tuple[str, str], dict[str, Any]]] = {}
        for ref, _key, docs_rows in data:
            for r in docs_rows:
                for e in r["entries"]:
                    k, stamp = (r["storeKey"], e["sourceFile"], e["imageName"]), (r["createdAt"] or "", ref)
                    if k not in latest or stamp > latest[k][0]:
                        latest[k] = (stamp, _check_row(ref, r, e))
        rows = [v[1] for v in latest.values()]
        rows.sort(key=lambda r: (r["timestamp"] or "", r["image_name"]), reverse=True)
        opts = {"stores": sorted({r["store_key"] for r in rows if r["store_key"]}),
                "cameras": sorted({r["camera_id"] for r in rows if r["camera_id"]}),
                "classes": sorted({r["litter_class"] for r in rows if r["litter_class"]})}

        def keep(r: dict[str, Any]) -> bool:
            if store and r["store_key"] != store or camera and r["camera_id"] != camera:
                return False
            if status and r["detection_status"] != status or litter_class and r["litter_class"] != litter_class:
                return False
            if min_confidence is not None and float(r["confidence_score"] or 0) < min_confidence:
                return False
            day = (r["timestamp"] or "")[:10]
            if date_from and day < date_from or date_to and day > date_to or job_id and r["job_id"] != job_id:
                return False
            return True
        sel = [r for r in rows if keep(r)]
        summ = {"total": len(sel), "import_ready": sum(r["import_ready"] for r in sel),
                "time_unknown": 0, "no_camera": sum(1 for r in sel if not r["camera_id"]),
                **{k: sum(1 for r in sel if r["detection_status"] == k)
                   for k in ("litter_detected", "clean", "view_blocked")}}
        return {"rows": sel[offset:offset + limit], "total": len(sel), "summary": summ, "options": opts,
                "columns": [], "problems": []}

    @app.get("/api/results/checks/{job_id}/{idx}/image.jpg")
    def check_image(job_id: str, idx: int) -> Response:
        return screenshot(job_id, idx)

    def _complete() -> Response:
        from backend.service.documents import DocumentError, complete_text
        s = service()
        try:
            name, text, n = complete_text(s.s3(), s.target)
        except DocumentError as exc:
            raise HTTPException(409, str(exc)) from None
        except Exception as exc:  # noqa: BLE001
            log.exception("complete CSV failed")
            raise HTTPException(503, f"Reading the reports from S3 failed ({type(exc).__name__}).") from None
        return Response(text.encode("utf-8"), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{name}"', "X-Report-Entries": str(n)})

    @app.get("/api/results/document.csv")
    def document_csv() -> Response:
        return _complete()

    @app.get("/api/v1/reports/complete.csv")
    def complete_v1() -> Response:
        return _complete()

    # ---------------------------------------------------------------- plain API (no UI)
    @app.post("/api/v1/analyze")
    async def analyze(video: UploadFile = File(...), recording_date: str = Form(...),
                      store_id: Optional[str] = Form(None), camera_id: Optional[str] = Form(None)) -> dict[str, Any]:
        s = service()
        path, tmp, name, sha = await _save_upload(video)
        job = await asyncio.to_thread(s.submit, path, tmp, name, sha, recording_date.strip(), store_id, camera_id)
        while True:                                       # the plain API waits for the S3 result
            j = s.jobs[job["id"]]
            if j["state"] not in ("queued", "running"):
                break
            await asyncio.sleep(0.5)
        if j["state"] != "done":
            code = 422 if j.get("stage") == "validating" else 503 if j["error"].startswith(("S3", "Client")) or \
                "S3" in (j["error"] or "") else 500
            raise HTTPException(code, j["error"] or "analysis failed")
        res = j["s3"]
        return {"status": "completed", "job_id": j["id"], "video": j["video_name"], "store": j["store"],
                "s3": {"bucket": s.target.bucket, "folder": res["folder"], "screenshots": res["screenshots"],
                       "individual_csv": res["individual_csv"], "complete_csv": res["complete"]["key"],
                       "complete_total_entries": res["complete"]["totalEntries"],
                       "complete_added": res["complete"]["added"]},
                "entries": j["entries"], "screenshots": public_job(j)["frames"],
                "duration_sec": j.get("duration_sec")}

    return app


def _dash_row(ref: str, e: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    idx = _idx(e)
    return {"timestamp": e["capturedAt"], "camera_id": e["cameraId"], "image_name": e["imageName"],
            "image_url": f"/api/sampled/jobs/{ref}/frames/{idx}/annotated.jpg?download=1",
            "litter_class": e["litterClass"], "confidence_score": e["confidenceScore"],
            "detection_status": e["detectionStatus"], "remark": e["remark"], "store_name": e["storeName"],
            "source_file": e["sourceFile"], "screenshot": idx, "row_kind": "screenshot"}


def _check_row(ref: str, row: dict[str, Any], e: dict[str, Any]) -> dict[str, Any]:
    idx = _idx(e)
    assigned = bool(row["storeKey"])
    return {"job_id": ref, "idx": idx, "image_url": f"/api/sampled/jobs/{ref}/frames/{idx}/annotated.jpg",
            "timestamp": e["capturedAt"], "time_warning": None, "camera_id": e["cameraId"],
            "camera_raw": e["cameraId"], "image_name": e["imageName"], "litter_class": e["litterClass"],
            "confidence_score": e["confidenceScore"], "detection_status": e["detectionStatus"], "remark": e["remark"],
            "cart_id": str(row["cartId"] or ""), "store_key": row["storeKey"], "store_name": row["storeName"],
            "store_flag": "" if assigned else "unassigned", "job_store_id": row["storeKey"] or None, "bundle": None,
            "import_ready": assigned and bool(e["cameraId"]),
            "import_issue": None if assigned and e["cameraId"] else
            ("store not registered in config/store_config.json" if not assigned else "no camera id")}


app = create_app()
