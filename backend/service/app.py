"""The database-free LDM backend: upload an image or a video + its date -> existing analysis -> S3. No SQLite, no
files kept.

Serves the UI's Dashboard, Image Analysis, Video Analysis (quick check), Results (/checks) and Alerts pages, plus the
plain API:

    POST /api/images                    multipart image (+ capture_date, store_id, camera_id) -> one-screenshot job
    POST /api/sampled/media             multipart video (+ recording_start, store_id, camera_id) -> four-screenshot job
    (UI uploads send only the file: store = config default_store, date = analysis date assigned at upload, IST)
    POST /api/v1/analyze                the endpoint for scheduled (cron) callers. Input: ``s3_uri`` of an image/video
                                        already in S3 (JSON or form; cart + day taken from ``.../MM-YYYY/
                                        DD-MM-YYYY/<cart>/<file>``) OR a multipart ``file`` (``video`` = earlier name);
                                        optional recording_date, store_id, camera_id. The extension picks the image or
                                        video analysis; waits; returns a success message + the S3 keys
    GET  /api/v1/health                 model + ROI + S3 target + default store (deployment check; not shown in the UI)
    GET  /api/v1/reports/complete.csv   YYYY_MM_DD_complete.csv (export day, IST) from S3
    GET  /api/dashboard, /api/alerts    statistics / litter alerts from validated results (filters: store, camera, dates)
    GET  /api/results/document.csv      six-column report (store_id, camera_id, timestamp, litter_class,
                                        confidence_score, detection_status) of every stored analysis
    GET  /api/detect/video/{id}/report?format=csv   the same report for one analysis (also report.csv in its folder)
    PUT  /api/cameras/{camera_id}/roi   one-time pavement calibration of a camera (polygons on an analysed screenshot)

Screenshot outcomes: LITTER_DETECTED / NO_LITTER_DETECTED; a screenshot that cannot be analysed (corrupted frame, no
monitored pavement determined) is an ERROR, reported separately and never as clean.

Persistence (backend/service/documents.py), ``<base>`` = ``<prefix>{MM-YYYY}/{DD-MM-YYYY}/{storeKey}/litter-detection/``,
flat: per analysis ``<base>{analysis_id}_screenshot_0N.jpg`` (annotated: pavement ROI + validated litter), merged into
the folder's ONE ``<base>YYYY_MM_DD.csv`` (every processed file of that cart and day); the complete CSV is built on
demand. Files with ``selfie`` in the name are never analysed (skipped by the scan and /api/v1/analyze, refused on upload). A job is COMPLETED only
after all of them are in S3. Job ids: the job is created under its INPUT id (``<stem>_<sha12>``) and, once analysed, also answers to its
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

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse

ROOT = Path(__file__).resolve().parents[2]
MAX_SHOTS = 12                  # moments of one video (backend/service/moments.py MAX_MOMENTS)
log = logging.getLogger("ldm.service")
MAX_UPLOAD_MB = int(os.getenv("LDM_MAX_UPLOAD_MB", os.getenv("MAX_VIDEO_UPLOAD_MB", "2048")))
MAX_IMAGE_MB = int(os.getenv("LDM_MAX_IMAGE_MB", os.getenv("MAX_IMAGE_UPLOAD_MB", "25")))
VIDEO_EXT = [".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"]
IMAGE_EXT = [".bmp", ".jpeg", ".jpg", ".png", ".webp"]
STARTED = time.time()
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
ANALYSIS_DATE_SOURCE = "analysis date"          # = backend/service/analysis.ANALYSIS_DATE_SOURCE
NOT_RECORDING_TIME = "NOT a recording timestamp"  # in the remark of analysis-date entries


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
        from backend.service.validation import SERVICE_CONFIDENCE, SERVICE_INFERENCE, Rules
        from backend.services.roi_service import RoiStore
        # monitored pavement ROI (backend/service/roi.py) + validation floor: service defaults, LDM_SETTINGS_JSON
        # overrides them
        self.settings = merged_settings({"roi": SERVICE_ROI, "confidence": SERVICE_CONFIDENCE,
                                         "inference": SERVICE_INFERENCE},
                                        json.loads(os.getenv("LDM_SETTINGS_JSON", "{}") or "{}"))
        self.rules = Rules.from_env()                   # backend/service/validation.py
        self.roi_on = not roi_disabled() and self.settings.roi.enabled
        # operator-calibrated pavement polygons per camera: config/camera_roi.json (written by /api/cameras/.../roi)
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
        self.scans: dict[str, dict[str, Any]] = {}         # folder scans (POST /api/v1/scan), newest last
        self.images: dict[tuple[str, int], bytes] = {}      # small cache of screenshots (also served from S3)
        self.events: list[dict[str, Any]] = []
        self.cache: dict[str, tuple[str, Any]] = {}         # S3 key -> (etag, parsed rows)
        self.where: dict[str, tuple[str, Optional[str]]] = {}   # analysis id -> (picture prefix, earlier csv/ folder)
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
            log.error("pavement ROI model not available: %s - screenshots without a calibrated camera ROI are reported as errors", exc)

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
               camera_id: Optional[str], kind: str = "video", day: Optional[dt.date] = None,
               source: Optional[str] = None, replace: bool = False) -> dict[str, Any]:
        """``replace``: after storing, delete earlier analyses' outputs of the same file (S3 inputs only)."""
        from backend.service.documents import input_ref, today
        ref = input_ref(name, sha)
        # the analysis date (Asia/Kolkata) is assigned when the upload is received: it names the S3 day folder and the
        # complete CSV, and is the capturedAt fallback when no recording time exists (marked, never a recording time)
        analysis_date = (day or today()).isoformat()          # an S3 input: the day of its source folder
        with self.lock:
            cur = self.jobs.get(ref)
            if cur and cur["state"] in ("queued", "running"):
                shutil.rmtree(tmp, ignore_errors=True)
                return {**cur, "duplicate_of_active": True}
            job = {"id": ref, "mode": "auto", "kind": kind, "state": "queued", "stage": "received",
                   "created_at": _now(), "video_name": name, "store_id": store_id, "camera_id": camera_id,
                   "recording": recording, "analysis_date": analysis_date, "media": None, "error": None,
                   "frames": [], "entries": [], "s3": None,
                   "analysis_id": None, "source": source, "_path": str(path), "_tmp": str(tmp), "_sha": sha,
                   "_replace": replace}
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
        from backend.service import report as rp
        from backend.service.documents import (DocumentError, analysis_ref, fingerprint, persist_analysis,
                                               remove_previous)
        job = self.jobs[ref]
        tmp = Path(job["_tmp"])
        t0 = time.perf_counter()
        aid: Optional[str] = None
        try:
            if job["state"] == "cancelled":
                return
            job.update(state="running", stage="analysing", started_at=_now())
            path = Path(job["_path"])
            day = dt.date.fromisoformat(job["analysis_date"])
            if job.get("kind") == "image":
                a = analyse_image(path, job["video_name"], job["recording"], engine=self.engine,
                                  settings=self.settings, export_settings=self.export_settings,
                                  store_id=job["store_id"], camera_id=job["camera_id"],
                                  allowed_classes=self.classes, roi_store=self.roi_store, analysis_date=day,
                                  rules=self.rules)
            else:
                try:
                    meta, _ = media_mod.probe(path, job["video_name"])
                    job["media"] = {k: meta.get(k) for k in ("width", "height", "fps", "frames", "duration_sec")}
                except Exception:  # noqa: BLE001
                    pass
                a = analyse_video(path, job["video_name"], job["recording"], engine=self.engine,
                                  settings=self.settings, export_settings=self.export_settings, workdir=tmp,
                                  store_id=job["store_id"], camera_id=job["camera_id"],
                                  allowed_classes=self.classes, roi_store=self.roi_store, analysis_date=day,
                                  rules=self.rules)
            if not a.entries:
                raise AnalysisError(f"No screenshot of this {job.get('kind', 'video')} could be analysed; "
                                    "nothing was stored.")
            roi = a.roi if a.roi.get("enabled") else None
            # the analysis' own identity (= its S3 folder): a retry with the same results reuses the folder and
            # completes it, a reanalysis with changed results gets a new one (documents.fingerprint)
            aid = analysis_ref(ref, fingerprint(entries=a.entries, store=(a.store_key, a.cart_id, a.store_name),
                                                screenshots=a.images, originals=a.originals, roi=roi))
            job.update(stage="generating_csv", entries=a.entries, store=_store(a), time_source=a.time_source,
                       roi=a.roi, timings_ms=a.timings_ms, analysis_id=aid, store_id=a.store_key or job["store_id"],
                       camera_id=a.camera_id or job["camera_id"])
            dated_only = (a.time_source or "").startswith(ANALYSIS_DATE_SOURCE)   # no recording time is known
            job["frames"] = [_frame(aid, {**s, "captured_at": None} if dated_only else s, s["idx"] in a.images,
                                    s["idx"] in a.originals) for s in a.screenshots]
            for idx, jpg in a.images.items():
                self.images[(aid, idx)] = jpg
            for idx, jpg in a.originals.items():
                self.images[(aid, -idx)] = jpg                  # originals under negative indexes
            with self.lock:
                self.jobs[aid] = job                            # the job also answers to its analysis id
            # the standard six-column report of this analysis (backend/service/report.py), from the same entries
            report_csv = rp.to_csv(rp.entries_report_rows(a.entries, a.store_key))
            res = persist_analysis(self.s3(), self.target, ref=aid, store_key=a.store_key, cart_id=a.cart_id,
                                   store_name=a.store_name, entries=a.entries, source=a.source,
                                   screenshots=a.images, analysed_at=a.analysed_at, originals=a.originals, roi=roi,
                                   day=day, report_csv=report_csv,
                                   rewrite_csv=bool(job.get("_replace")))   # overwrite: the day CSV is written again
            if job.get("_replace"):
                # overwrite: the new result is stored and verified; now the earlier results of this file go
                try:
                    res["replaced"] = remove_previous(self.s3(), self.target, store_key=a.store_key, day=day,
                                                      file_name=job["video_name"], keep=aid)
                except Exception as exc:  # noqa: BLE001 - the new result stays valid; report what was not removed
                    log.exception("removing earlier results of %s failed", job["video_name"])
                    res["replaced"], res["replace_error"] = [], f"{type(exc).__name__}: check s3:DeleteObject"
            job.update(state="done", stage="completed", finished_at=_now(), s3=res,
                       duration_sec=round(time.perf_counter() - t0, 1))
            what = ("already stored (duplicate submission, nothing added) in" if res["individual_existed"]
                    else f"{res['entries']} screenshot result(s) stored in")
            self.event("info", f"{job['video_name']}: {what} s3://{self.target.bucket}/{res['individual_csv']}")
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
        """[(analysis_id, key, rows)] of every stored analysis (ETag-cached): each input file of a day folder's CSV
        (its analysis id = its latest pictures in that folder), and the per-analysis CSVs of the earlier layouts.
        Also refreshes ``self.where`` = {analysis_id: (picture prefix, earlier csv/ folder or None)}."""
        from backend.service import documents as docs
        objs: list[dict[str, Any]] = []
        token = None
        while True:
            kw: dict[str, Any] = {"Bucket": self.target.bucket, "Prefix": self.target.prefix}
            if token:
                kw["ContinuationToken"] = token
            r = self.s3().list_objects_v2(**kw)
            objs += r.get("Contents", [])
            if not r.get("IsTruncated"):
                break
            token = r.get("NextContinuationToken")
        pictures: dict[str, dict[str, str]] = {}          # folder -> {analysis_id: last modified}
        for o in objs:
            base, _, name = o["Key"].rpartition("/")
            m = docs.SHOT_NAME_RE.fullmatch(name)
            if m:
                seen = pictures.setdefault(base + "/", {})
                seen[m.group(1)] = max(seen.get(m.group(1), ""), str(o.get("LastModified") or ""))
        out, where = [], {}
        for o in objs:
            key = o["Key"]
            p = docs.parse_individual_key(self.target, key)
            if p:
                out.append((p["ref"], key, self.rows(key, o.get("ETag"))))
                where[p["ref"]] = (p["folder"], p["csv_folder"])
                continue
            d = docs.parse_day_key(self.target, key)
            if not d:
                continue
            for src, sub in docs.split_by_source(self.rows(key, o.get("ETag"))).items():
                ref = docs.ref_for_source(src, pictures.get(d["base"], {}),
                                          next((x.get("etag", "") for r in sub for x in r["sourceFiles"]), ""))
                # the day CSV keeps no analysis time: its folder's day orders it against earlier layouts
                sub = [{**r, "createdAt": r["createdAt"] or f"{d['day'].isoformat()}T23:59:59+05:30"} for r in sub]
                out.append((ref, key, sub))
                where[ref] = (f"{d['base']}{ref}_", None)
        self.where = where
        return out

    def records(self) -> list[dict[str, Any]]:
        """Screenshot records of every stored analysis (latest analysis per input): the single source of the
        Results page, the CSV report, the dashboard and the alerts (backend/service/report.py)."""
        from backend.service import report as rp
        try:
            return rp.latest_records(self.individual())
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, f"Reading results from S3 failed ({type(exc).__name__}).") from None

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
        folder, csv_folder = self.where[aid]         # key prefix of the pictures (flat) / img/ folder (earlier layout)
        roi = self._roi_json(folder)
        image = bool(entries) and Path(entries[0]["sourceFile"]).suffix.lower() in IMAGE_EXT
        stored = self._folder_names(folder)
        frames = []
        for e in entries:
            shot = _shot_from_entry(e, roi)
            frames.append(_frame(aid, shot, f"screenshot_{shot['idx']:02d}.jpg" in stored if stored is not None
                                 else shot["outcome"] != "ERROR", f"original_{shot['idx']:02d}.jpg" in stored
                                 if stored is not None else True))
        m = re.search(r"(\d{2})-(\d{2})-(\d{4})/(?:[^/]+/)?litter-detection/", folder)   # {DD-MM-YYYY}[/{cart}]
        analysis_date = f"{m.group(3)}-{m.group(2)}-{m.group(1)}" if m else None
        return {"id": ref, "analysis_id": aid, "mode": "auto", "kind": "image" if image else "video",
                "analysis_date": analysis_date,
                "state": "done", "stage": "completed",
                "created_at": rows[0]["createdAt"] if rows else None, "video_name": entries[0]["sourceFile"]
                if entries else ref, "store_id": rows[0]["storeKey"] or None if rows else None,
                "camera_id": entries[0]["cameraId"] or None if entries else None, "media": None, "error": None,
                "frames": frames, "entries": entries, "roi": roi,
                "store": {"storeKey": rows[0]["storeKey"] if rows else ""},
                "s3": {"folder": folder, "csv_folder": csv_folder, "individual_csv": key,
                       "report_csv": f"{csv_folder}report.csv" if csv_folder and "report.csv" in (
                           self._folder_names(csv_folder) or ()) else None,
                       "screenshots": [f"{folder}screenshot_{f['idx']:02d}.jpg" for f in frames
                                       if f["annotated_url"]]}}

    def _folder_names(self, folder: str) -> Optional[set[str]]:
        """File names stored in an analysis folder (None when S3 cannot be listed)."""
        try:
            r = self.s3().list_objects_v2(Bucket=self.target.bucket, Prefix=folder, MaxKeys=100)
            return {o["Key"][len(folder):] for o in r.get("Contents", [])}
        except Exception:  # noqa: BLE001
            return None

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


LITTER, CLEAN, ERROR = "LITTER_DETECTED", "NO_LITTER_DETECTED", "ERROR"   # the only screenshot outcomes


def _roi_health(s: Any) -> dict[str, Any]:
    r = s.settings.roi
    return {"enabled": s.roi_on, "model": r.model, "loaded": s.roi_loaded, "error": s.roi_error,
            "mode": r.detection_mode, "on_failure": r.on_failure}


def _store(a: Any) -> dict[str, Any]:
    return {"storeKey": a.store_key, "cartId": a.cart_id, "storeName": a.store_name, "registered": bool(a.store_key)}


def _frame(ref: str, s: dict[str, Any], has_image: bool, original: bool = False) -> dict[str, Any]:
    """One screenshot in the shape the Video Analysis page reads (frontend/api/sampledTypes.ts SampledFrame).
    ``outcome``: LITTER_DETECTED / NO_LITTER_DETECTED, or ERROR (operational error: not analysed, never clean).
    ``has_image``: the annotated screenshot exists; ``original``: the as-analysed screenshot exists."""
    base = f"/api/sampled/jobs/{ref}/frames/{s['idx']}"
    dets = [d for d in s.get("detections") or [] if d.get("status") == "confirmed"]     # validated litter only
    outcome = s.get("outcome") if s.get("outcome") in (LITTER, CLEAN) else ERROR
    return {"idx": s["idx"], "frame_idx": s.get("frame_idx"), "video_time_sec": s.get("video_time_sec"),
            "video_timestamp": hhmmss(s.get("video_time_sec")), "recording_timestamp": s.get("captured_at"),
            "status": "saved" if has_image else "failed", "outcome": outcome,
            "error": s.get("error") if outcome == ERROR else None,
            "error_type": s.get("error_type") if outcome == ERROR else None,
            "detections": dets, "litter_count": len(dets), "detection_count": len(dets),
            "counts": {"confirmed": len(dets)},
            "original_url": f"{base}/original.jpg" if has_image and original else None,
            "download_original_url": f"{base}/original.jpg?download=1" if has_image and original else None,
            "annotated_url": f"{base}/annotated.jpg" if has_image else None,
            "download_annotated_url": f"{base}/annotated.jpg?download=1" if has_image else None,
            "image_size": s.get("image_size"), "roi": s.get("roi")}


def _idx(e: dict[str, Any]) -> int:
    """Screenshot number of an entry: ``<video>_s<n>.jpg`` -> n; an analysed image (``<stem>_<sha8>.jpg``) -> 1."""
    from backend.service.report import screenshot_idx
    return screenshot_idx(e)


def _shot_from_entry(e: dict[str, Any], roi: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """A screenshot rebuilt from its CSV entry (after a restart; the boxes themselves are in the image) and the
    analysis' roi.json (absent for analyses stored before the ROI restoration)."""
    from backend.service import report as rp
    outcome = rp.outcome_of(e)
    dets = [{"class": c, "confidence": round(p / 100, 4), "status": "confirmed"} for c, p in rp.objects_of(e)]
    dated_only = NOT_RECORDING_TIME in (e.get("remark") or "")    # capturedAt = the analysis date, not recorded
    out = {"idx": _idx(e), "captured_at": None if dated_only else e["capturedAt"], "detections": dets,
           "outcome": outcome, "error": rp.error_of(e) or None}
    if roi and roi.get("enabled"):
        size = roi.get("frame_size")
        out["image_size"] = size
        out["roi"] = {"applied": bool(roi.get("applied")), "source": roi.get("source"),
                      "camera_id": roi.get("camera_id"), "confidence": roi.get("confidence"),
                      "area_frac": roi.get("area_frac"), "reliable": roi.get("reliable"),
                      "reason": roi.get("reason"), "polygons": roi.get("polygons") or [], "frame_size": size}
    return out


def lifecycle(job: dict[str, Any]) -> str:
    state, stage = job.get("state"), job.get("stage")
    return {"done": "COMPLETED", "cancelled": "CANCELLED", "failed": "FAILED", "queued": "QUEUED"}.get(
        state, {"analysing": "RUNNING_DETECTION", "generating_csv": "GENERATING_REPORT"}.get(stage, "PROCESSING"))


def job_summary(job: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Binary result of one analysis: LITTER_DETECTED when a screenshot has validated litter, NO_LITTER_DETECTED when
    the judged screenshots are all clean, ERROR when no screenshot could be judged. Operational errors are counted
    separately and never as clean."""
    frames = job.get("frames") or []
    if not frames:
        return None
    done = job["state"] == "done"
    litter = [f for f in frames if f["outcome"] == LITTER]
    clean = [f for f in frames if f["outcome"] == CLEAN]
    errors = [f for f in frames if f["outcome"] == ERROR]
    n = sum(f["litter_count"] for f in frames)
    overall = (LITTER if litter else CLEAN if clean else ERROR) if done else         "FAILED" if job["state"] == "failed" else ""
    classes: dict[str, int] = {}
    for f in litter:
        for d in f["detections"]:
            classes[d["class"]] = classes.get(d["class"], 0) + 1
    return {"overall_analysis_status": overall, "detection_status": overall,
            "total_objects_detected": n, "litter_count": n, "class_counts": classes,
            "screenshots_planned": 1 if job.get("kind") == "image" else 4,
            "screenshots_analysed": len(litter) + len(clean),
            "screenshots_litter": len(litter), "screenshots_clean": len(clean), "screenshots_error": len(errors),
            "errors": [{"idx": f["idx"], "error_type": f.get("error_type"), "error": f.get("error")} for f in errors],
            "processing_duration_seconds": job.get("duration_sec", ""),
            "note": (f"Stored in S3: {job['s3']['individual_csv']}" if job.get("s3") else "")}


def public_job(job: dict[str, Any]) -> dict[str, Any]:
    done = job["state"] == "done"
    frames = job.get("frames") or []
    rid = job["id"]
    out = {k: v for k, v in job.items() if not k.startswith("_") and k not in ("entries", "recording")}
    out.update(lifecycle=lifecycle(job), frames=frames, identity=None, standard_outputs=None, csv_url=None,
               reports={"report_csv": f"/api/detect/video/{rid}/report?format=csv",
                        "detection_csv": f"/api/detect/video/{rid}/report?format=csv",
                        "document_csv": f"/api/detect/video/{rid}/report?format=document",
                        "summary_json": f"/api/sampled/jobs/{rid}/summary.json"} if done else None,
               summary=job_summary(job))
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
    _no_selfie(name)                                     # UI uploads: a selfie is refused, nothing is kept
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


# ``.../<MM-YYYY>/<DD-MM-YYYY>/<cart>/<file>`` e.g. training_bot/12-2026/08-12-2026/54/counter_a0ff3a60fd5b02de.jpg;
# the earlier order ``.../<cart>/<MM-YYYY>/<DD-MM-YYYY>/<file>`` is still recognised, so such a file is never filed
# under the default store. The two never match the same key.
_SRC_MONTH, _SRC_DAY = r"(?P<mm>\d{2})-(?P<my>\d{4})", r"(?P<dd>\d{2})-(?P<dm>\d{2})-(?P<dy>\d{4})"
SOURCE_KEY_RES = (re.compile(rf"^(?:.+/)?{_SRC_MONTH}/{_SRC_DAY}/(?P<cart>\d{{1,9}})/[^/]+$"),
                  re.compile(rf"^(?:.+/)?(?P<cart>\d{{1,9}})/{_SRC_MONTH}/{_SRC_DAY}/[^/]+$"))


def _source_buckets(s: Service) -> set[str]:
    """Buckets an ``s3_uri`` may name: LDM_SOURCE_BUCKETS (comma separated), default the output bucket."""
    return {b.strip() for b in os.getenv("LDM_SOURCE_BUCKETS", s.target.bucket).split(",") if b.strip()}


def _parse_source(s: Service, uri: str) -> tuple[str, str, Optional[str], Optional[dt.date]]:
    """(bucket, key, cart number, day) of ``s3://bucket/key`` (or a bare key in the output bucket)."""
    uri = uri.strip()
    if uri.startswith("s3://"):
        bucket, _, key = uri[5:].partition("/")
    else:
        bucket, key = s.target.bucket, uri.lstrip("/")
    if not bucket or not key or key.endswith("/") or ".." in key.split("/"):
        raise HTTPException(422, f"s3_uri {uri!r} is not s3://<bucket>/<key of an image or video>.")
    if bucket not in _source_buckets(s):
        raise HTTPException(403, f"Bucket {bucket!r} is not an allowed source (LDM_SOURCE_BUCKETS).")
    if s.target.prefix and key.startswith(s.target.prefix):
        raise HTTPException(422, "s3_uri points into the results folder; send the source image or video.")
    m = next((m for p in SOURCE_KEY_RES if (m := p.fullmatch(key))), None)
    if not m:
        return bucket, key, None, None
    g = m.groupdict()
    if (g["mm"], g["my"]) != (g["dm"], g["dy"]):
        raise HTTPException(422, f"s3_uri {uri!r}: month folder {g['mm']}-{g['my']} does not match day folder "
                                 f"{g['dd']}-{g['dm']}-{g['dy']}.")
    try:
        day = dt.date(int(g["dy"]), int(g["dm"]), int(g["dd"]))
    except ValueError:
        raise HTTPException(422, f"s3_uri {uri!r}: {g['dd']}-{g['dm']}-{g['dy']} is not a date.") from None
    return bucket, key, str(int(g["cart"])), day


def _download_source(s: Service, bucket: str, key: str, max_mb: int, what: str) -> tuple[Path, Path, str, str]:
    """(path, temp dir, file name, sha256) of an S3 object, streamed to an isolated temporary directory."""
    import hashlib
    from backend.core import s3 as s3core
    name = Path(key).name
    try:
        head = s.s3().head_object(Bucket=bucket, Key=key)
    except Exception as exc:  # noqa: BLE001
        if s3core._is_missing(exc):
            raise HTTPException(404, f"s3://{bucket}/{key} does not exist.") from None
        raise HTTPException(503, f"Reading s3://{bucket}/{key} failed ({type(exc).__name__}): check the AWS "
                                 "credentials and their read permission.") from None
    if int(head.get("ContentLength") or 0) > max_mb * (1 << 20):
        raise HTTPException(413, f"The {what} is larger than {max_mb} MB.")
    tmp = Path(tempfile.mkdtemp(prefix="ldm_job_"))
    path = tmp / "input" / name
    path.parent.mkdir()
    h, size = hashlib.sha256(), 0
    try:
        body = s.s3().get_object(Bucket=bucket, Key=key)["Body"]
        with open(path, "wb") as f:
            while chunk := body.read(1 << 20):
                size += len(chunk)
                h.update(chunk)
                f.write(chunk)
        if size == 0:
            raise HTTPException(422, f"s3://{bucket}/{key} is empty.")
    except HTTPException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(503, f"Reading s3://{bucket}/{key} failed ({type(exc).__name__}).") from None
    return path, tmp, name, h.hexdigest()


def _captured_day(value: Optional[str]) -> Optional[dt.date]:
    """The "Captured date" of the Analysis page (YYYY-MM-DD, India time): the day the result is filed under (S3 day
    folder, capturedAt when the file carries no recording time). None = today. A bad or future date -> 422."""
    v = (value or "").strip()
    if not v:
        return None
    from backend.service.documents import today
    try:
        d = dt.date.fromisoformat(v) if re.fullmatch(r"\d{4}-\d{2}-\d{2}", v) else None
    except ValueError:
        d = None
    if d is None:
        raise HTTPException(422, f"captured_date {v!r} is not a date (YYYY-MM-DD).")
    if d > today():
        raise HTTPException(422, "captured_date cannot be in the future.")
    return d


SELFIE_RE = re.compile(r"selfie", re.IGNORECASE)


def is_selfie(name: str) -> bool:
    """A selfie picture (``selfie`` in the file name, any case) is a different kind of photo: never analysed."""
    return bool(SELFIE_RE.search(Path(name or "").name))


def _no_selfie(name: str) -> None:
    if is_selfie(name):
        raise HTTPException(422, f"{Path(name).name} is a selfie image; selfie images are not analysed.")


def _kind(name: str) -> tuple[str, list[str], int]:
    suffix = Path(name).suffix.lower()
    if suffix in IMAGE_EXT:
        return "image", IMAGE_EXT, MAX_IMAGE_MB
    if suffix in VIDEO_EXT:
        return "video", VIDEO_EXT, MAX_UPLOAD_MB
    raise HTTPException(422, f"Unsupported file type {suffix!r}; send an image {IMAGE_EXT} or a video {VIDEO_EXT}.")


# ============================================================================================ folder scan
# POST /api/v1/scan: every image / video of one day under the source root ``<root><MM-YYYY>/<DD-MM-YYYY>/<cart>/<file>``
# (all carts found, or the ones asked for) that has no results yet is analysed one after the other, exactly as
# /api/v1/analyze does with its s3_uri. Root: the request's ``s3_prefix``, else LDM_SCAN_ROOT.
DEFAULT_SCAN_ROOT = "s3://ai-training-bot/training_bot/"
SCANS_KEPT = 20


def _scan_root(s: Service, uri: str) -> tuple[str, str]:
    """(bucket, key prefix ending in "/") of the source root; the bucket must be an allowed source."""
    uri = (uri or os.getenv("LDM_SCAN_ROOT", DEFAULT_SCAN_ROOT)).strip()
    if not uri.startswith("s3://"):
        raise HTTPException(422, f"s3_prefix {uri!r} is not s3://<bucket>/<folder>/.")
    bucket, _, root = uri[5:].partition("/")
    root = root.strip("/")
    if not bucket or ".." in root.split("/"):
        raise HTTPException(422, f"s3_prefix {uri!r} is not s3://<bucket>/<folder>/.")
    if bucket not in _source_buckets(s):
        raise HTTPException(403, f"Bucket {bucket!r} is not an allowed source (LDM_SOURCE_BUCKETS).")
    root = f"{root}/" if root else ""
    if bucket == s.target.bucket and s.target.prefix and root.startswith(s.target.prefix):
        raise HTTPException(422, "s3_prefix points into the results folder; give the source folder.")
    return bucket, root


def _sub_dirs(s3: Any, bucket: str, prefix: str) -> list[str]:
    """Names of the folders directly under ``prefix``."""
    names: list[str] = []
    kw: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix, "Delimiter": "/"}
    while True:
        r = s3.list_objects_v2(**kw)
        names += [p["Prefix"][len(prefix):].rstrip("/") for p in r.get("CommonPrefixes", [])]
        if not r.get("IsTruncated"):
            return names
        kw["ContinuationToken"] = r.get("NextContinuationToken")


def _carts(value: Any) -> Optional[set[str]]:
    """The ``cart`` field: none (= every cart folder), one number / ``cart_<N>``, or a list of them."""
    if value in (None, "", []):
        return None
    items = value if isinstance(value, list) else str(value).split(",")
    out = set()
    for v in items:
        m = re.fullmatch(r"(?:cart_)?(\d{1,9})", str(v).strip())
        if not m:
            raise HTTPException(422, f"cart {v!r} is not a cart number.")
        out.add(str(int(m.group(1))))
    return out


def _already_analysed(s: Service, cart: str, day: dt.date, name: str) -> bool:
    """A result ``<output dir>/<stem>_<sha12>_…`` of this file exists for this cart and day (no download needed)."""
    from backend.core import s3 as s3core
    from backend.service.documents import input_ref, output_dir
    head = f"{output_dir(s.target, f'cart_{cart}', day)}{input_ref(name, '')}"
    rest = re.compile(r"[0-9a-f]{12}_")
    return any(rest.match(k[len(head):]) for k in s3core.list_keys(s.s3(), s.target.bucket, head))


def plan_scan(s: Service, bucket: str, root: str, day: dt.date, carts: Optional[set[str]],
              overwrite: bool) -> list[dict[str, Any]]:
    """The files of ``day`` under ``root``: one entry per image / video. ``overwrite`` (default): every file is analysed
    and its earlier results are replaced; else files that already have results are ``skipped``."""
    from backend.core import s3 as s3core
    day_root = f"{root}{day:%m-%Y}/{day:%d-%m-%Y}/"         # <root><MM-YYYY>/<DD-MM-YYYY>/<cart>/<file>
    names = [c for c in _sub_dirs(s.s3(), bucket, day_root) if c.isdigit()]
    found = sorted({str(int(c)) for c in names} & carts if carts else {str(int(c)) for c in names}, key=int)
    files = []
    for cart in found:
        folder = next(c for c in names if str(int(c)) == cart)
        prefix = f"{day_root}{folder}/"
        for key in sorted(s3core.list_keys(s.s3(), bucket, prefix)):
            name = key[len(prefix):]
            if "/" in name or Path(name).suffix.lower() not in IMAGE_EXT + VIDEO_EXT:
                continue                                  # sub-folders and other files are not inputs
            selfie = is_selfie(name)                      # listed, never analysed
            skip = selfie or not overwrite and _already_analysed(s, cart, day, name)
            files.append({"cart": cart, "file": name, "s3_uri": f"s3://{bucket}/{key}",
                          "kind": "image" if Path(name).suffix.lower() in IMAGE_EXT else "video",
                          "state": "skipped" if skip else "pending",
                          "reason": "selfie image (not analysed)" if selfie else
                          "already analysed (results exist for this cart and day)" if skip else None})
    return files


def run_scan(s: Service, scan: dict[str, Any]) -> None:
    """Analyse the pending files of a scan one after the other (one download on disk at a time)."""
    day = dt.date.fromisoformat(scan["date"])
    try:
        for f in scan["files"]:
            if f["state"] != "pending":
                continue
            f["state"] = "running"
            bucket, _, key = f["s3_uri"][5:].partition("/")
            try:
                _, _, max_mb = _kind(key)
                path, tmp, name, sha = _download_source(s, bucket, key, max_mb, f["kind"])
                job = s.submit(path, tmp, name, sha, day.isoformat() if f["kind"] == "image" else "",
                               f"cart_{f['cart']}", None, f["kind"], day, f["s3_uri"], scan["overwrite"])
                while (j := s.jobs[job["id"]])["state"] in ("queued", "running"):
                    time.sleep(0.5)
            except HTTPException as exc:
                f.update(state="failed", error=str(exc.detail))
                continue
            if j["state"] != "done":
                f.update(state="failed", job_id=j["id"], error=j.get("error") or "analysis failed")
                continue
            frames = j.get("frames") or []
            f.update(state="done", job_id=j["id"], screenshots=len(frames),
                     litter_screenshots=sum(1 for x in frames if x.get("outcome") == LITTER),
                     screenshot_keys=j["s3"]["screenshots"], csv=j["s3"]["individual_csv"],
                     already_stored=j["s3"]["individual_existed"], replaced=j["s3"].get("replaced", []),
                     **({"replace_error": j["s3"]["replace_error"]} if j["s3"].get("replace_error") else {}))
    except Exception as exc:  # noqa: BLE001 - a scan never dies silently
        log.exception("scan %s crashed", scan["id"])
        scan["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        for f in scan["files"]:
            if f["state"] in ("pending", "running"):
                f.update(state="failed", error=f["error"] if f.get("error") else "scan stopped")
        scan.update(state="failed" if scan.get("error") else "done", finished_at=_now())
        s.event("info" if scan["state"] == "done" else "error",
                f"scan {scan['id']}: {_scan_counts(scan)}")


def _scan_counts(scan: dict[str, Any]) -> dict[str, int]:
    out = {k: 0 for k in ("total", "pending", "running", "done", "skipped", "failed")}
    for f in scan["files"]:
        out[f["state"]] += 1
    out["total"] = len(scan["files"])
    return out


def public_scan(scan: dict[str, Any]) -> dict[str, Any]:
    return {**{k: v for k, v in scan.items() if not k.startswith("_")}, "counts": _scan_counts(scan)}


# ============================================================================================ /api/v1 (shared)
_URL_KEYS = ("original_url", "download_original_url", "annotated_url", "download_annotated_url")


def _unlinked(frame: dict[str, Any]) -> dict[str, Any]:
    """A screenshot without the links to this service's own image routes (the S3 keys in ``s3`` name the files)."""
    return {**frame, **{k: None for k in _URL_KEYS}}


def v1_router(links: bool = True) -> APIRouter:
    """The plain API for scheduled callers: POST /api/v1/analyze (``s3_uri`` or an upload), GET /api/v1/health,
    GET /api/v1/reports/complete.csv. Served by this app and also mounted by the main backend (backend/main.py), where
    ``links=False``: it has no routes for this service's screenshot URLs. The Service (model, S3 client, worker) is
    created on first use."""
    router = APIRouter()

    @router.get("/api/v1/health")
    def health_v1() -> dict[str, Any]:
        s = service()
        from backend.services import garbage_export as ge
        st, _how = ge.resolve_store(s.export_settings.store_config, None, None)
        return {"status": "ok", "model": s.engine.version, "classes": len(s.engine.class_names),
                "validation": s.settings.validation.enabled, "roi": _roi_health(s),
                "s3": {"bucket": s.target.bucket, "region": s.target.region, "prefix": s.target.prefix},
                "default_store": {"storeKey": st.key, "cartId": st.cart_id} if st else None, "database": None}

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

    @router.get("/api/v1/reports/complete.csv")
    def complete_v1() -> Response:
        return _complete()

    @router.post("/api/v1/analyze")
    async def analyze(request: Request) -> dict[str, Any]:
        """One image or one video -> the image analysis (1 screenshot) or the video analysis (4 screenshots), chosen by
        the file extension -> annotated pictures + CSVs in S3 -> success message. For scheduled (cron) callers.

        Input, JSON or form fields:
        * ``s3_uri``: ``s3://<bucket>/<key>`` of a file already in S3 (bucket in LDM_SOURCE_BUCKETS). From a key
          ``.../<MM-YYYY>/<DD-MM-YYYY>/<cart>/<file>`` (earlier order ``.../<cart>/<MM-YYYY>/<DD-MM-YYYY>/<file>``
          still recognised) the cart (-> store ``cart_<cart>``, results folder ``<cart>``) and the day (-> capture
          date and results day folder) are taken; or
        * ``file`` (multipart upload; ``video`` = earlier name).
        Optional: ``recording_date`` (YYYY-MM-DD or YYYY-MM-DDTHH:MM[:SS]; else the S3 day folder / the NVR file name /
        the analysis date, marked), ``store_id``, ``camera_id``."""
        from starlette.datastructures import UploadFile as StarletteUpload
        from backend.service.analysis import AnalysisError, capture_time
        if request.headers.get("content-type", "").startswith("application/json"):
            try:
                body = await request.json()
            except ValueError:
                raise HTTPException(422, "The JSON body is malformed.") from None
            if not isinstance(body, dict):
                raise HTTPException(422, "The JSON body must be an object.")
            upload = None
        else:
            body = await request.form()
            upload = next((v for v in (body.get("file"), body.get("video")) if isinstance(v, StarletteUpload)), None)

        def field(name: str, limit: int) -> str:
            v = body.get(name)
            if v is not None and not isinstance(v, (str, int)):
                raise HTTPException(422, f"{name} must be text.")
            v = str(v or "").strip()
            if len(v) > limit:
                raise HTTPException(422, f"{name} is longer than {limit} characters.")
            return v

        s3_uri, recording = field("s3_uri", 1024), field("recording_date", 40)
        store_id, camera_id = field("store_id", 64), field("camera_id", 40)
        if bool(s3_uri) == bool(upload):
            raise HTTPException(422, "Send either s3_uri (a file already in S3) or the file itself as 'file'.")
        if store_id.isdigit():
            store_id = f"cart_{int(store_id)}"           # a bare cart number
        s = service()
        day: Optional[dt.date] = None
        name_in = s3_uri.rsplit("/", 1)[-1] if s3_uri else (upload.filename or "")
        if is_selfie(name_in):
            return {"status": "skipped", "file": Path(name_in).name, "source": s3_uri or None,
                    "message": f"{Path(name_in).name} is a selfie image; selfie images are not analysed, nothing "
                               "was stored."}
        if s3_uri:
            bucket, key, cart, day = _parse_source(s, s3_uri)
            kind, exts, max_mb = _kind(key)
            if cart:
                if store_id and store_id != f"cart_{cart}":
                    raise HTTPException(422, f"store_id {store_id!r} contradicts the cart folder {cart!r} of s3_uri.")
                store_id = f"cart_{cart}"
            recording = recording or (day.isoformat() if day and kind == "image" else "")
        else:
            kind, exts, max_mb = _kind(upload.filename or "")
        if recording and kind == "image":
            try:
                capture_time(recording)                     # refuse a bad date before anything is kept
            except AnalysisError as exc:
                raise HTTPException(422, str(exc)) from None
        if s3_uri:
            path, tmp, name, sha = await asyncio.to_thread(_download_source, s, bucket, key, max_mb, kind)
        else:
            path, tmp, name, sha = await _save_upload(upload, exts, max_mb, kind)
        job = await asyncio.to_thread(s.submit, path, tmp, name, sha, recording, store_id or None,
                                      camera_id or None, kind, day,
                                      f"s3://{bucket}/{key}" if s3_uri else None, bool(s3_uri))
        while True:                                       # the plain API waits for the S3 result
            j = s.jobs[job["id"]]
            if j["state"] not in ("queued", "running"):
                break
            await asyncio.sleep(0.5)
        if j["state"] != "done":
            err = j.get("error") or "analysis failed"
            code = 422 if j.get("stage") == "validating" else 503 if "S3" in err else 500
            raise HTTPException(code, err)
        res = j["s3"]
        shots = public_job(j)["frames"] if links else [_unlinked(f) for f in public_job(j)["frames"]]
        litter = sum(1 for f in shots if f.get("outcome") == LITTER)
        return {"status": "success", "kind": kind, "job_id": j["id"], "file": j["video_name"],
                "source": j.get("source"), "analysis_date": j["analysis_date"],
                "message": f"{kind.capitalize()} {j['video_name']} analysed ({len(shots)} screenshot(s), "
                           f"{litter} with litter); annotated image(s) and CSV stored in "
                           f"s3://{s.target.bucket}/{res['base']}",
                "store": j["store"],
                "s3": {"bucket": s.target.bucket, "folder": res["base"], "screenshots": res["screenshots"],
                       "csv": res["individual_csv"], "already_stored": res["individual_existed"],
                       "replaced": res.get("replaced", []),
                       **({"replace_error": res["replace_error"]} if res.get("replace_error") else {})},
                "entries": j["entries"], "screenshots": shots,
                "duration_sec": j.get("duration_sec")}

    @router.post("/api/v1/scan", status_code=202)
    async def scan(request: Request, response: Response) -> dict[str, Any]:
        """Find and analyse every new image / video of one day under the source root (JSON body, every field
        optional): ``s3_prefix`` (default LDM_SCAN_ROOT, else s3://ai-training-bot/training_bot/), ``date``
        (YYYY-MM-DD, default today in India time), ``cart`` (a number, ``cart_<N>`` or a list; default every cart
        folder), ``overwrite`` (default true: every file is analysed and its earlier results in the output folder are
        replaced; false: files that already have results are skipped), ``wait`` (default true). Files under
        ``<root><MM-YYYY>/<DD-MM-YYYY>/<cart>/`` are analysed one after the other. By default the call answers (200)
        when all are done, with every file's result; ``wait: false`` answers at once (202) and the progress is at
        GET /api/v1/scan/{scan_id}. One scan runs at a time (409 while one is running)."""
        body: Any = {}
        if (await request.body()).strip():
            try:
                body = await request.json()
            except ValueError:
                raise HTTPException(422, "The JSON body is malformed.") from None
        if not isinstance(body, dict):
            raise HTTPException(422, "The JSON body must be an object.")
        from backend.service.documents import today
        s = service()
        bucket, root = _scan_root(s, str(body.get("s3_prefix") or ""))
        try:
            day = _captured_day(str(body.get("date") or "")) or today()
        except HTTPException as exc:
            raise HTTPException(422, str(exc.detail).replace("captured_date", "date")) from None
        carts = _carts(body.get("cart"))
        overwrite = body.get("overwrite", True) not in (False, "false", "0", 0)
        with s.lock:
            busy = next((x for x in s.scans.values() if x["state"] == "running"), None)
        if busy:
            raise HTTPException(409, f"Scan {busy['id']} is still running; follow it at /api/v1/scan/{busy['id']}.")
        try:
            files = await asyncio.to_thread(plan_scan, s, bucket, root, day, carts, overwrite)
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, f"Listing s3://{bucket}/{root} failed ({type(exc).__name__}): check the AWS "
                                     "credentials and their list permission.") from None
        sid = f"scan_{dt.datetime.now(IST):%Y%m%d_%H%M%S}_{os.urandom(3).hex()}"
        job = {"id": sid, "state": "running", "created_at": _now(), "finished_at": None, "error": None,
               "s3_prefix": f"s3://{bucket}/{root}", "date": day.isoformat(),
               "carts": sorted({f["cart"] for f in files}, key=int), "overwrite": overwrite, "files": files}
        with s.lock:
            if any(x["state"] == "running" for x in s.scans.values()):
                raise HTTPException(409, "Another scan has just started.")
            s.scans[sid] = job
            for old in [k for k, v in s.scans.items() if v["state"] != "running"][:-SCANS_KEPT]:
                s.scans.pop(old)
        threading.Thread(target=run_scan, args=(s, job), name=f"ldm-{sid}", daemon=True).start()
        if body.get("wait", True) in (False, "false", "0", 0):
            return {**public_scan(job), "status_url": f"/api/v1/scan/{sid}",
                    "message": f"{_scan_counts(job)['pending']} file(s) of {day:%d-%m-%Y} to analyse "
                               f"({_scan_counts(job)['skipped']} already analysed) in {len(job['carts'])} cart "
                               "folder(s)."}
        # default: answer when every file is analysed (a client that gives up does not stop the scan)
        while job["state"] == "running":
            await asyncio.sleep(1)
        c = _scan_counts(job)
        response.status_code = 200
        return {"status": "success" if job["state"] == "done" and not c["failed"] else
                          "partial" if job["state"] == "done" and c["done"] else "failed",
                **public_scan(job),
                "message": f"Scan of {day:%d-%m-%Y} finished in {len(job['carts'])} cart folder(s): {c['done']} "
                           f"analysed, {c['skipped']} already analysed (skipped), {c['failed']} failed; "
                           f"{sum(len(f.get('replaced') or []) for f in job['files'])} earlier output file(s) "
                           "overwritten."
                           + (f" Error: {job['error']}" if job.get("error") else "")}

    @router.get("/api/v1/scan/{scan_id}")
    def scan_status(scan_id: str) -> dict[str, Any]:
        sc = service().scans.get(scan_id)
        if sc is None:
            raise HTTPException(404, "Scan not found (scans are kept in memory: a restart forgets them).")
        return public_scan(sc)

    @router.get("/api/v1/scans")
    def scans() -> dict[str, Any]:
        return {"scans": [{k: v for k, v in public_scan(x).items() if k != "files"}
                          for x in reversed(list(service().scans.values()))]}

    return router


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
                  "detail": (f"calibrated camera ROI + automatic pavement ROI ({s.settings.roi.model})" if s.roi_loaded
                             else f"pavement ROI model not available ({s.roi_error}): uncalibrated cameras cannot be analysed"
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

    # ---------------------------------------------------------------- dashboard + alerts (validated results only)
    def _filters(store: Optional[str], camera: Optional[str], date_from: Optional[str],
                 date_to: Optional[str]) -> dict[str, Optional[str]]:
        for d in (date_from, date_to):
            if d and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
                raise HTTPException(422, f"date {d!r} must be YYYY-MM-DD")
        return {"store": store or None, "camera": camera or None, "date_from": date_from or None,
                "date_to": date_to or None}

    def _options(recs: list[dict[str, Any]]) -> dict[str, list[str]]:
        return {"stores": sorted({r["store_id"] for r in recs if r["store_id"]}),
                "cameras": sorted({r["camera_id"] for r in recs if r["camera_id"]}),
                "classes": sorted({c for r in recs for c, _ in r["objects"]})}

    @app.get("/api/dashboard")
    def dashboard(store: Optional[str] = None, camera: Optional[str] = None, date_from: Optional[str] = None,
                  date_to: Optional[str] = None) -> dict[str, Any]:
        from backend.service import report as rp
        recs = service().records()
        sel = rp.select(recs, **_filters(store, camera, date_from, date_to))
        return {**rp.dashboard(sel), "options": _options(recs),
                "filters": _filters(store, camera, date_from, date_to)}

    @app.get("/api/alerts")
    def alerts(store: Optional[str] = None, camera: Optional[str] = None, date_from: Optional[str] = None,
               date_to: Optional[str] = None, limit: int = Query(100, ge=1, le=500),
               offset: int = Query(0, ge=0)) -> dict[str, Any]:
        from backend.service import report as rp
        recs = service().records()
        items = rp.alerts(rp.select(recs, **_filters(store, camera, date_from, date_to)))
        return {"alerts": items[offset:offset + limit], "total": len(items), "options": _options(recs)}

    # ---------------------------------------------------------------- camera pavement calibration
    def _camera_out(cam: str, rec: dict[str, Any]) -> dict[str, Any]:
        return {"camera_id": cam, "source": rec.get("source"), "polygons": rec.get("polygons") or [],
                "frame_size": rec.get("frame_size"), "calibrated": rec.get("source") in ("manual", "sam_click"),
                "calibrated_by": rec.get("calibrated_by"), "note": rec.get("note"),
                "created_at": rec.get("created_at"), "updated_at": rec.get("updated_at"),
                "reference": rec.get("reference")}

    @app.get("/api/cameras")
    def cameras() -> dict[str, Any]:
        from backend.service.roi import calibrated
        return {"cameras": [_camera_out(k, v) for k, v in sorted(calibrated(service().roi_store).items())]}

    @app.get("/api/cameras/roi")
    def camera_rois() -> dict[str, Any]:
        doc = service().roi_store.all()
        return {"cameras": [_camera_out(k, v) for k, v in sorted(doc.items()) if isinstance(v, dict)]}

    @app.put("/api/cameras/{camera_id}/roi")
    def calibrate_camera(camera_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """One-time pavement calibration of a camera: polygons (normalised 0..1, drawn on an analysed screenshot of
        that camera) + the screenshot they were drawn on (``job_id``, ``idx``) - its view signature lets later
        uploads of the same camera be recognised and reuse the polygons. Body:
        {"polygons": [{"points": [[x, y], ...], "holes": []}], "job_id": "...", "idx": 1, "note": "..."}"""
        import cv2
        import numpy as np
        from backend.services import roi_service as rsv
        cam = camera_id.strip()
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,40}", cam) or cam.lower() in ("upload", "unknown", "__global__"):
            raise HTTPException(422, "camera_id must be 1-40 characters of A-Z a-z 0-9 . _ -")
        try:
            polys = rsv.validate_polygons(body.get("polygons"))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        job_id, idx = str(body.get("job_id") or ""), int(body.get("idx") or 1)
        s = service()
        jpg = s.screenshot(job_id, idx, original=True) if job_id and 1 <= idx <= MAX_SHOTS else None
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR) if jpg else None
        if img is None:
            raise HTTPException(422, "job_id / idx must name an analysed screenshot whose original is stored "
                                     "(the polygons are drawn on it)")
        h, w = img.shape[:2]
        mask = rsv.polygons_mask(polys, img.shape)
        old = s.roi_store.get(cam) or {}
        now = _now()
        rec = {"polygons": polys, "source": "manual", "confidence": 1.0, "needs_review": False,
               "frame_signature": rsv.frame_signature(img), "frame_size": [int(w), int(h)],
               "area_frac": round(float(mask.mean()), 4), "reference": {"job_id": job_id, "idx": idx},
               "calibrated_by": str(body.get("calibrated_by") or "operator")[:60],
               "note": str(body.get("note") or "")[:300],
               "created_at": old.get("created_at") if old.get("source") == "manual" else now, "updated_at": now}
        s.roi_store.put(cam, rec)
        s.event("info", f"pavement ROI of camera {cam} calibrated ({len(polys)} polygon(s), "
                        f"{rec['area_frac']:.0%} of the frame)")
        return _camera_out(cam, rec)

    @app.delete("/api/cameras/{camera_id}/roi")
    def delete_calibration(camera_id: str) -> dict[str, Any]:
        s = service()
        if s.roi_store.get(camera_id) is None:
            raise HTTPException(404, "camera has no stored pavement ROI")
        s.roi_store.put(camera_id, None)
        return {"camera_id": camera_id, "deleted": True}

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
                     recording_start: Optional[str] = Form(None, max_length=40),
                     captured_date: Optional[str] = Form(None, max_length=10)) -> dict[str, Any]:
        s = service()
        day = _captured_day(captured_date)
        path, tmp, name, sha = await _save_upload(file)
        # optional (API compatibility); the upload UI sends none: the worker then uses a verified recording time
        # (NVR file name / trusted container metadata) or else the analysis date, marked as such
        recording = (recording_start or "").strip()
        job = await asyncio.to_thread(s.submit, path, tmp, name, sha, recording, store_id or None, camera_id or None,
                                      "video", day)
        if job["duplicate_of_active"]:
            response.status_code = 200
        return {"id": job["id"], "filename": name, "job_id": job["id"], "job_state": job["state"],
                "analysis_date": job["analysis_date"],
                "duplicate_of_active": job["duplicate_of_active"], "previously_received": []}

    # ---------------------------------------------------------------- image analysis
    @app.post("/api/images", status_code=201)
    async def upload_image(response: Response, file: UploadFile = File(...),
                           capture_date: Optional[str] = Form(None, max_length=40),
                           store_id: Optional[str] = Form(None, max_length=64),
                           camera_id: Optional[str] = Form(None, max_length=40),
                           captured_date: Optional[str] = Form(None, max_length=10)) -> dict[str, Any]:
        """One image (+ optional capture date YYYY-MM-DD or YYYY-MM-DDTHH:MM[:SS]; without one the analysis date is
        used, marked as such) -> a one-screenshot job; poll it at /api/sampled/jobs/{job_id} like a video analysis."""
        from backend.service.analysis import AnalysisError, capture_time
        capture_date = (capture_date or "").strip()
        if capture_date:
            try:
                capture_time(capture_date)                # refuse a bad date before the upload is kept
            except AnalysisError as exc:
                raise HTTPException(422, str(exc)) from None
        day = _captured_day(captured_date)
        s = service()
        path, tmp, name, sha = await _save_upload(file, IMAGE_EXT, MAX_IMAGE_MB, "image")
        job = await asyncio.to_thread(s.submit, path, tmp, name, sha, capture_date, store_id or None,
                                      camera_id or None, "image", day)
        if job["duplicate_of_active"]:
            response.status_code = 200
        return {"id": job["id"], "filename": name, "job_id": job["id"], "job_state": job["state"],
                "analysis_date": job["analysis_date"],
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
        if not 1 <= idx <= MAX_SHOTS:
            raise HTTPException(404, "Not found")
        jpg = service().screenshot(job_id, idx)
        if jpg is None:
            raise HTTPException(404, "Screenshot not found")
        headers = {"Content-Disposition": f'attachment; filename="screenshot_{idx:02d}.jpg"'} if download else {}
        return Response(jpg, media_type="image/jpeg", headers=headers)

    @app.get("/api/sampled/jobs/{job_id}/frames/{idx}/original.jpg")
    def original(job_id: str, idx: int, download: bool = False) -> Response:
        if not 1 <= idx <= MAX_SHOTS:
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
    def video_report(job_id: str, format: str = "table") -> Any:
        """``format=csv``: the standard six-column report of this analysis (store_id, camera_id, timestamp,
        litter_class, confidence_score, detection_status); ``document``: the stored 11-column document;
        ``table``: the six-column rows as JSON."""
        from backend.core import s3 as s3core
        from backend.service import report as rp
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
        store_key = (j.get("store") or {}).get("storeKey") or j.get("store_id") or ""
        rows = rp.entries_report_rows(j["entries"], store_key)
        if format == "csv":
            name = f"{j.get('analysis_id') or job_id}_report.csv"
            return Response(rp.to_csv(rows).encode("utf-8"), media_type="text/csv; charset=utf-8",
                            headers={"Content-Disposition": f'attachment; filename="{name}"',
                                     "X-Report-Entries": str(len(rows))})
        return {"total": len(rows), "rows": rows, "columns": rp.REPORT_COLUMNS,
                "summary": {k: sum(1 for r in rows if r["detection_status"] == k) for k in (LITTER, CLEAN)}}

    # ---------------------------------------------------------------- results
    @app.get("/api/results/checks")
    def checks(store: Optional[str] = None, camera: Optional[str] = None, status: Optional[str] = None,
               litter_class: Optional[str] = None, date_from: Optional[str] = None, date_to: Optional[str] = None,
               job_id: Optional[str] = None, limit: int = Query(100, ge=1, le=500),
               offset: int = Query(0, ge=0)) -> dict[str, Any]:
        """One row per analysed screenshot (latest analysis per input). ``detection_status``: LITTER_DETECTED /
        NO_LITTER_DETECTED; screenshots that could not be analysed are ERROR rows with the reason."""
        from backend.service import report as rp
        recs = service().records()
        sel = rp.select(recs, **_filters(store, camera, date_from, date_to))
        if status:
            sel = [r for r in sel if r["outcome"] == status.upper()]
        if litter_class:
            sel = [r for r in sel if any(c == litter_class for c, _ in r["objects"])]
        if job_id:
            sel = [r for r in sel if r["analysis_id"] == job_id]
        rows = [_check_row(r) for r in sel]
        summ = {"total": len(rows), LITTER: sum(1 for r in sel if r["outcome"] == LITTER),
                CLEAN: sum(1 for r in sel if r["outcome"] == CLEAN),
                ERROR: sum(1 for r in sel if r["outcome"] == ERROR),
                "litter_objects": sum(len(r["objects"]) for r in sel)}
        return {"rows": rows[offset:offset + limit], "total": len(rows), "summary": summ, "options": _options(recs)}

    @app.get("/api/results/checks/{job_id}/{idx}/image.jpg")
    def check_image(job_id: str, idx: int) -> Response:
        return screenshot(job_id, idx)

    @app.get("/api/results/document.csv")
    def document_csv(store: Optional[str] = None, camera: Optional[str] = None, date_from: Optional[str] = None,
                     date_to: Optional[str] = None) -> Response:
        """The standard six-column CSV report of every stored analysis (latest per input), filtered."""
        from backend.service import report as rp
        sel = rp.select(service().records(), **_filters(store, camera, date_from, date_to))
        rows = rp.report_rows(sel)
        name = f"litter_report_{dt.datetime.now(IST):%Y_%m_%d}.csv"
        return Response(rp.to_csv(rows).encode("utf-8"), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{name}"',
                                 "X-Report-Entries": str(len(rows))})

    app.include_router(v1_router())
    return app


def _check_row(r: dict[str, Any]) -> dict[str, Any]:
    objs = [{"litter_class": c, "confidence_score": p} for c, p in r["objects"]]
    return {"job_id": r["analysis_id"], "idx": r["idx"],
            "image_url": f"/api/sampled/jobs/{r['analysis_id']}/frames/{r['idx']}/annotated.jpg",
            "original_url": f"/api/sampled/jobs/{r['analysis_id']}/frames/{r['idx']}/original.jpg",
            "timestamp": r["timestamp"], "store_id": r["store_id"], "store_key": r["store_id"],
            "camera_id": r["camera_id"], "image_name": r["image_name"], "source_file": r["source_file"],
            "detection_status": r["outcome"], "litter_count": len(objs), "objects": objs,
            "litter_class": objs[0]["litter_class"] if objs else "",
            "confidence_score": f"{objs[0]['confidence_score']:.2f}" if objs else "",
            "error": r["error"] or None}


app = create_app()
