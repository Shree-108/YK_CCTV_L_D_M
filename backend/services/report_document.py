"""User-facing CSV downloads in the store/day DOCUMENT schema - the ONE serializer behind both download buttons:

* Video Analysis "Download CSV"  GET /api/detect/video/{job_id}/report?format=document  -> ``build`` (one analysis)
* Results "Export CSV"           GET /api/results/document.csv                        -> ``build_cumulative``

Exactly these 11 columns, in this order (the same as storage/daily_csv, backend/services/daily_csv.py)::

    storeKey, cartId, storeName, date, entries, totalEntries, sourceFiles, parserVersion, lastSyncedAt, createdAt,
    updatedAt

ONE ROW = ONE STORE ON ONE RECORDING DAY (India time). Nothing here detects, filters or stores anything: it only reads
the authoritative database (sampled_jobs / sampled_frames / sampled_media) - never a previously downloaded CSV.

* entries      daily_csv.job_entries - the importer-contract entry schema (capturedAt, cameraId, imageName, litterClass,
               confidenceScore, detectionStatus, remark, storeName, sourceFile) with the same clean / litter_detected /
               view_blocked rules as the daily CSV and the S3 upload. JSON string. No job id, tracking id or boxes.
* duplicates   the existing rule: imageName = ``<video>_s<n>.jpg``, so a re-scan of the same video is a duplicate. The
               cumulative export keeps ONE set of entries per video, from its LATEST completed analysis (owner decision
               2026-11-30); every superseded analysis is reported, never dropped silently.
* storeKey / cartId / storeName
               from config/store_config.json, resolved by the analysis' store or camera. Unresolved -> all three empty
               (never the internal ``UNASSIGNED`` marker) + reported as missing.
* date         start of the recording day, ``YYYY-MM-DDT00:00:00+05:30``.
* sourceFiles  [{key, etag, lastModified}] per video in the row: key = original file name, etag = MD5 of the stored
               video (the S3 ETag of a single-part upload), lastModified = the stored file's modification time. Empty
               etag / lastModified when the stored video is gone (reported).
* parserVersion / lastSyncedAt / createdAt / updatedAt
               when every entry of the row is in the stored day document (storage/daily_csv/<day>.csv, same store and
               date, identical entries): that document's values. Otherwise the records were never synchronised:
               lastSyncedAt is empty (reported), createdAt / updatedAt = the first / last completion time of the
               analyses in the row, parserVersion = the current daily_csv.PARSER_VERSION.

``validate`` checks every row before export; a row that fails is never sent (the routes answer 422).
"""
from __future__ import annotations

import datetime as dt
import logging
import re
from pathlib import Path
from typing import Any, Optional

from backend.services import daily_csv as dc
from backend.services import garbage_export as ge

log = logging.getLogger(__name__)

COLUMNS = dc.COLUMNS
STATUSES = ("clean", "litter_detected", "view_blocked")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T00:00:00\+05:30$")
ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+05:30$")
ETAG_RE = re.compile(r"^[0-9a-f]{32}$")
NO_TIME_HINT = "enter Recording start on the upload form"

_SOURCE_CACHE: dict[tuple[str, str, int, int], dict[str, str]] = {}    # MD5 of a video, by (name, path, size, mtime)


class ReportError(ValueError):
    """The document cannot be exported (no rows, or a row failed validation)."""


def _iso_or_empty(v: Optional[str]) -> str:
    if not v:
        return ""
    try:
        t = dt.datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return ""
    return dc.iso(t) if t.tzinfo else ""


def _done_at(job: dict[str, Any]) -> str:
    return _iso_or_empty(job.get("finished_at")) or _iso_or_empty(job.get("created_at"))


def _stored_row(storage_dir: Path, store_key: str, day: str) -> Optional[dict[str, Any]]:
    path = dc.daily_dir(storage_dir) / dc.file_name(day)
    try:
        rows = dc.read_rows(path)
    except (dc.DailyCsvError, ValueError):          # foreign header / broken JSON: treat as not synchronised
        return None
    return next((r for r in rows if r["storeKey"] == store_key and r["date"] == dc.day_start(day)), None)


def _source(video: str, path: Optional[Path], stored: Optional[dict[str, Any]]) -> dict[str, str]:
    """{key, etag, lastModified} of the stored video (MD5 cached per file version); when the file is gone, the
    values recorded for it in the stored day document, else empty."""
    p = Path(path) if path else None
    if p is not None and p.is_file():
        st = p.stat()
        k = (video, str(p), st.st_size, st.st_mtime_ns)
        if k not in _SOURCE_CACHE:
            _SOURCE_CACHE[k] = dc.source_file_info(video, p)
        return dict(_SOURCE_CACHE[k])
    rec = next((s for s in (stored or {}).get("sourceFiles", []) if s.get("key") == video and s.get("etag")), None)
    if rec is not None:
        return {"key": video, "etag": rec["etag"], "lastModified": rec.get("lastModified", "")}
    return {"key": video, "etag": "", "lastModified": ""}


def build_document(query: Any, settings: Any, storage_dir: Path, jobs: list[dict[str, Any]],
                   allowed_classes: Optional[set[str]] = None,
                   ) -> tuple[list[dict[str, Any]], list[str], dict[str, int]]:
    """(document rows, missing-information notes, counts) of finished analyses (``sampled_jobs`` rows).

    Analyses are taken oldest -> newest by completion time; a later analysis of the same video replaces the earlier
    one (the existing duplicate rule: same sourceFile + imageName)."""
    missing: list[str] = []
    stats = {"analyses": len(jobs), "analyses_exported": 0, "superseded": 0, "no_time_screenshots": 0,
             "failed": 0, "entries": 0, "rows": 0, "videos": 0}
    per_video: dict[str, dict[str, Any]] = {}
    for job in sorted(jobs, key=lambda j: (_done_at(j), j["id"])):
        try:
            info, entries, no_time = dc.job_entries(query, settings, job["id"], allowed_classes)
        except ge.ExportError as exc:
            stats["failed"] += 1
            missing.append(f"analysis {job['id']} could not be read and is not exported: {ge.one_line(str(exc))}")
            continue
        if no_time:
            stats["no_time_screenshots"] += no_time
            missing.append(f"{info['video']}: {no_time} screenshot(s) of analysis {job['id']} have no trustworthy "
                           f"recording time and are not in entries ({NO_TIME_HINT})")
        if not entries:
            continue
        if info["video"] in per_video:
            stats["superseded"] += 1
        per_video[info["video"]] = {"job": job, "info": info, "entries": entries, "done_at": _done_at(job)}

    unassigned = sorted(v for v, r in per_video.items() if r["info"]["store_key"] == dc.UNASSIGNED)
    if unassigned:
        missing.append("storeKey/cartId/storeName: the store or camera is not registered in config/store_config.json "
                       f"for {len(unassigned)} video(s); exported with empty store fields")
    if stats["superseded"]:
        missing.append(f"{stats['superseded']} earlier analysis(es) of re-scanned videos were replaced by the latest "
                       "analysis of the same video (same sourceFile + imageName)")

    groups: dict[tuple[str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for rec in per_video.values():
        for e in rec["entries"]:
            groups.setdefault((rec["info"]["store_key"], dc.day_of(e["capturedAt"])), []).append((e, rec))

    rows: list[dict[str, Any]] = []
    for (store_key, day), items in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        items.sort(key=lambda it: (dt.datetime.fromisoformat(it[0]["capturedAt"]), it[0]["cameraId"],
                                   it[0]["imageName"]))
        mine = [e for e, _ in items]
        recs = list({id(r): r for _, r in items}.values())
        latest = max(recs, key=lambda r: r["done_at"])["info"]
        stored = _stored_row(storage_dir, store_key, day)
        sources: list[dict[str, str]] = []
        for rec in recs:
            if not any(s["key"] == rec["info"]["video"] for s in sources):
                sources.append(_source(rec["info"]["video"], rec["info"].get("video_path"), stored))
        for s in sources:
            if not s["etag"]:
                missing.append(f"sourceFiles ({day}): the stored video {s['key']} is not on disk, so etag/"
                               "lastModified are empty")
        synced = stored is not None and all(e in stored["entries"] for e in mine)
        if synced:
            pv = stored.get("parserVersion")
            meta = {"parserVersion": int(pv) if str(pv).isdigit() else dc.PARSER_VERSION,
                    "lastSyncedAt": stored.get("lastSyncedAt", ""), "createdAt": stored.get("createdAt", ""),
                    "updatedAt": stored.get("updatedAt", "")}
        else:
            missing.append(f"lastSyncedAt ({day}): these records are not in the stored day document "
                           f"storage/daily_csv/{day}.csv (analysed before it existed, or a re-scan of a video already "
                           "in it); createdAt/updatedAt = analysis completion time")
            times = sorted(r["done_at"] for r in recs if r["done_at"])
            meta = {"parserVersion": dc.PARSER_VERSION, "lastSyncedAt": "",
                    "createdAt": times[0] if times else "", "updatedAt": times[-1] if times else ""}
        assigned = store_key != dc.UNASSIGNED
        rows.append({"storeKey": store_key if assigned else "",
                     "cartId": int(latest["cart_id"]) if assigned and str(latest["cart_id"]).isdigit() else "",
                     "storeName": latest["store_name"] if assigned else "",
                     "date": dc.day_start(day), "entries": mine, "totalEntries": len(mine),
                     "sourceFiles": sources, **meta})
    stats.update(analyses_exported=len({id(r["job"]) for r in per_video.values()}), videos=len(per_video),
                 entries=sum(r["totalEntries"] for r in rows), rows=len(rows))
    return rows, list(dict.fromkeys(missing)), stats


def build(query: Any, settings: Any, storage_dir: Path, job: dict[str, Any],
          allowed_classes: Optional[set[str]] = None) -> tuple[list[dict[str, Any]], list[str]]:
    """Video Analysis "Download CSV": the document rows of ONE finished analysis (its own four screenshots)."""
    rows, missing, _ = build_document(query, settings, storage_dir, [job], allowed_classes)
    return rows, missing


def build_cumulative(query: Any, settings: Any, storage_dir: Path, allowed_classes: Optional[set[str]] = None,
                     ) -> tuple[list[dict[str, Any]], list[str], dict[str, int]]:
    """Results "Export CSV": every finished four-screenshot analysis in the database (Results history)."""
    jobs = query("SELECT * FROM sampled_jobs WHERE state='done' ORDER BY created_at, id", ())
    return build_document(query, settings, storage_dir, jobs, allowed_classes)


def validate(rows: list[dict[str, Any]], allow_empty: bool = False) -> list[str]:
    """Problems that block the export. Empty list = every row is schema-valid."""
    errs: list[str] = []
    if not rows:
        return [] if allow_empty else ["no document rows: no screenshot of this analysis has a trustworthy "
                                       "recording time"]
    seen: set[tuple[str, str]] = set()
    for n, r in enumerate(rows, start=1):
        where = f"row {n}"
        if list(r) != COLUMNS:
            errs.append(f"{where}: columns {list(r)} != {COLUMNS}")
            continue
        if r["storeKey"] and (not ge.STORE_KEY_RE.match(r["storeKey"]) or ge.PLACEHOLDER_RE.match(r["storeKey"])):
            errs.append(f"{where}: storeKey {r['storeKey']!r} is not a valid store folder name")
        if not (r["cartId"] == "" or (isinstance(r["cartId"], int) and not isinstance(r["cartId"], bool))):
            errs.append(f"{where}: cartId {r['cartId']!r} is not numeric")
        if r["storeName"] and not r["storeKey"]:    # a configured store may not have a known name yet (left empty)
            errs.append(f"{where}: storeName is set but storeKey is empty")
        if not DATE_RE.match(str(r["date"])):
            errs.append(f"{where}: date {r['date']!r} is not a day start in India time")
        if (r["storeKey"], r["date"]) in seen:
            errs.append(f"{where}: storeKey + date appear twice")
        seen.add((r["storeKey"], r["date"]))
        ents, srcs = r["entries"], r["sourceFiles"]
        if not isinstance(ents, list) or not ents:
            errs.append(f"{where}: entries is empty")
            ents = []
        if r["totalEntries"] != len(ents):
            errs.append(f"{where}: totalEntries {r['totalEntries']} != {len(ents)} entries")
        if not isinstance(srcs, list) or not srcs:
            errs.append(f"{where}: sourceFiles is empty")
            srcs = []
        keys = set()
        for s in srcs:
            if not isinstance(s, dict) or list(s) != ["key", "etag", "lastModified"] or not s["key"]:
                errs.append(f"{where}: sourceFiles item {s!r} is not {{key, etag, lastModified}}")
                continue
            if s["key"] in keys:
                errs.append(f"{where}: sourceFiles lists {s['key']!r} twice")
            if s["etag"] and not ETAG_RE.match(s["etag"]):
                errs.append(f"{where}: etag {s['etag']!r} is not an MD5")
            if s["lastModified"] and not ISO_RE.match(s["lastModified"]):
                errs.append(f"{where}: lastModified {s['lastModified']!r} is not ISO 8601 +05:30")
            keys.add(s["key"])
        pairs: set[tuple[str, str]] = set()
        for e in ents:
            if not isinstance(e, dict) or list(e) != dc.ENTRY_FIELDS:
                errs.append(f"{where}: an entry does not have the importer fields {dc.ENTRY_FIELDS}")
                continue
            if not ISO_RE.match(e["capturedAt"]) or e["capturedAt"][:10] != r["date"][:10]:
                errs.append(f"{where}: entry capturedAt {e['capturedAt']!r} is not on {r['date'][:10]} (+05:30)")
            if e["detectionStatus"] not in STATUSES:
                errs.append(f"{where}: entry detectionStatus {e['detectionStatus']!r}")
            if e["sourceFile"] not in keys:
                errs.append(f"{where}: entry sourceFile {e['sourceFile']!r} is not in sourceFiles")
            if (e["sourceFile"], e["imageName"]) in pairs:
                errs.append(f"{where}: duplicate entry {e['imageName']!r}")
            pairs.add((e["sourceFile"], e["imageName"]))
        if not isinstance(r["parserVersion"], int) or r["parserVersion"] < 1:
            errs.append(f"{where}: parserVersion {r['parserVersion']!r}")
        if r["lastSyncedAt"] and not ISO_RE.match(r["lastSyncedAt"]):
            errs.append(f"{where}: lastSyncedAt {r['lastSyncedAt']!r} is not ISO 8601 +05:30")
        for k in ("createdAt", "updatedAt"):
            if not ISO_RE.match(str(r[k])):
                errs.append(f"{where}: {k} {r[k]!r} is missing or not ISO 8601 +05:30")
        if ISO_RE.match(str(r["createdAt"])) and ISO_RE.match(str(r["updatedAt"])) and \
                dt.datetime.fromisoformat(r["updatedAt"]) < dt.datetime.fromisoformat(r["createdAt"]):
            errs.append(f"{where}: updatedAt is before createdAt")
    return errs


def to_csv(rows: list[dict[str, Any]]) -> str:
    """Same writer as the stored day files (UTF-8, RFC 4180 quoting, CRLF, compact JSON cells). Every cell value is
    validated text, a number or JSON starting with ``[``, so nothing can start a spreadsheet formula."""
    return dc.to_csv(rows)


def missing_header(missing: list[str]) -> str:
    """The missing-information notes as one ASCII header value (X-Report-Missing)."""
    text = " | ".join(dict.fromkeys(missing))
    return text.encode("ascii", "replace").decode("ascii")[:1500]


def download_name(rows: list[dict[str, Any]]) -> str:
    """Video Analysis "Download CSV" file name: ``YYYY_MM_DD.csv`` of the CCTV recording day (India time) of the
    analysed screenshots - nothing else. Several recording days -> the latest; none -> today in India time."""
    days = sorted(str(r["date"])[:10] for r in rows if DATE_RE.match(str(r.get("date", ""))))
    day = days[-1] if days else dt.datetime.now(dc.IST).strftime("%Y-%m-%d")
    return f"{day.replace('-', '_')}.csv"


def cumulative_download_name(now: Optional[dt.datetime] = None) -> str:
    """Results "Export CSV" file name: ``YYYY_MM_DD_complete.csv`` of the export date in India time."""
    return (now or dt.datetime.now(dc.IST)).astimezone(dc.IST).strftime("%Y_%m_%d") + "_complete.csv"


def response_headers(filename: str, missing: list[str], entries: int) -> dict[str, str]:
    """Download headers shared by both routes. X-Report-Missing lists what could not be filled or exported."""
    headers = {"Content-Disposition": f'attachment; filename="{filename}"', "X-Report-Entries": str(entries),
               "Access-Control-Expose-Headers": "Content-Disposition, X-Report-Entries, X-Report-Missing"}
    if missing:
        headers["X-Report-Missing"] = missing_header(missing)
    return headers
