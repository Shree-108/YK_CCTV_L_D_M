"""S3 persistence of the analysis outputs - the only permanent storage of the application.

Layout (``LDM_S3_PREFIX`` = optional root, e.g. ``detection/``; ``{MM-YYYY}/{DD-MM-YYYY}`` = the analysis day, India
time - the source folder's day for an S3 input; ``{cart}`` = the cart number of a ``cart_<N>`` store (``54``), else the
storeKey; ``<base>`` = ``<prefix>{cart}/{MM-YYYY}/{DD-MM-YYYY}/litter-detection/``), e.g.
``s3://ai-training-bot/detection/54/12-2026/08-12-2026/litter-detection/``::

    <base>img/{analysis_id}/screenshot_01.jpg ..   annotated (video: 4, image: 1)
    <base>img/{analysis_id}/original_01.jpg ..     as analysed
    <base>img/{analysis_id}/roi.json               pavement polygons
    <base>csv/{analysis_id}/YYYY_MM_DD.csv         individual CSV
    <base>csv/{analysis_id}/report.csv             six-column report of the analysis
    <base>csv/YYYY_MM_DD_complete.csv              cumulative CSV of the store and day

* ``storeKey`` = the resolved store of config/store_config.json (``cart_unassigned`` only when the config cannot
  resolve any store, not even its ``default_store``).
* ``YYYY_MM_DD`` of the individual CSV = the recording / capture day (India time) of the first entry; of the complete
  CSV = the processing (export) day.
* ``analysis_id`` = ``<file stem>_<12 hex of the input's SHA-256>_<10 hex of the analysis fingerprint>``. The
  fingerprint covers the entries, the store, the ROI and the bytes of every stored picture, so a RETRY of the same
  analysis (same input, same results) lands in the same folder and completes it; a REANALYSIS with changed results
  gets its own folder and never touches the earlier one.
* Both CSVs use the 11-column store/day document schema (backend/services/daily_csv.py): one row per store and recording
  day, ``entries`` merged inside that row, ``sourceFiles`` one item per input file. One video contributes its four
  screenshot entries, one image one entry.

Write rules - nothing valid is ever overwritten:
* pictures, roi.json and the individual CSV are created with ``If-None-Match: *``. On a retry an object that already
  holds the same bytes counts as done; different bytes are refused (409) - with the fingerprinted folder that only
  happens when a stored object was tampered with. An existing individual CSV is accepted when it holds exactly this
  analysis' entries.
* the complete CSV is read -> validated -> merged -> written with ``If-Match`` on the ETag that was read (or
  ``If-None-Match: *`` when the day's file is created); a conflict re-reads and merges again. An entry is identified by
  (sourceFile, imageName): a retry changes nothing, a reanalysis replaces that screenshot's entry (the latest analysis
  of an input counts, once). A new day's file is created from the authoritative per-analysis CSVs of the store, in
  analysis order, so history is never lost.
* every write carries its SHA-256 and is verified; the complete CSV is also read back and checked for the new entries.
* writes are restricted to keys under the prefix; a malformed or foreign existing document is left untouched (409).
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import os
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from backend.core import s3 as s3core
from backend.services import daily_csv as dc

COLUMNS = dc.COLUMNS
IST = dc.IST
UNASSIGNED_DIR = "cart_unassigned"
OUTPUT_DIR = "litter-detection"       # the detection type folder (next to e.g. uniform-detection/)
IMG_DIR = "img"
CSV_DIR = "csv"
STORE_DIR_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
CART_KEY_RE = re.compile(r"^cart_(\d{1,9})$")      # storeKey of a cart -> its folder is the bare cart number
REF_RE = re.compile(r"^[A-Za-z0-9_-]{1,120}$")
_DAYPATH = r"(\d{2})-(\d{4})/(\d{2})-(\d{2})-(\d{4})"
_STORE = r"([A-Za-z0-9._-]{1,64})"
INDIVIDUAL_RE = re.compile(rf"^{_STORE}/{_DAYPATH}/{OUTPUT_DIR}/{CSV_DIR}/([A-Za-z0-9_-]{{1,120}})/"
                           r"(\d{4}_\d{2}_\d{2})\.csv$")
COMPLETE_RE = re.compile(rf"^{_STORE}/{_DAYPATH}/{OUTPUT_DIR}/{CSV_DIR}/(\d{{4}})_(\d{{2}})_(\d{{2}})_complete\.csv$")
SCREENSHOT = "screenshot_{:02d}.jpg"
ORIGINAL = "original_{:02d}.jpg"
ROI_JSON = "roi.json"
REPORT_CSV = "report.csv"            # standard six-column report of the analysis (backend/service/report.py)
RETRIES = 12                          # conditional-write conflicts are retried with jittered back-off


class DocumentError(RuntimeError):
    """A stored object is malformed / foreign / conflicting - nothing was overwritten."""


@dataclass(frozen=True)
class Target:
    bucket: str
    region: str
    prefix: str                       # "" or ending with "/"

    @classmethod
    def from_env(cls) -> "Target":
        prefix = os.getenv("LDM_S3_PREFIX", "").strip().lstrip("/")
        if prefix and not prefix.endswith("/"):
            prefix += "/"
        if prefix and not re.fullmatch(r"[A-Za-z0-9._/-]{1,200}", prefix):
            raise DocumentError(f"LDM_S3_PREFIX {prefix!r} has characters outside [A-Za-z0-9._/-]")
        return cls(os.getenv("LDM_S3_BUCKET", "yk-litter-detection-data").strip(),
                   os.getenv("AWS_REGION", os.getenv("AWS_DEFAULT_REGION", "ap-south-1")).strip(), prefix)


def client(t: Target) -> Any:
    """boto3 client from the standard AWS credential chain (environment, profile, IAM role); no keys handled here."""
    import boto3
    return boto3.client("s3", region_name=t.region)


# ============================================================================================ layout
def input_ref(file_name: str, sha256_hex: str) -> str:
    """``<file stem>_<12 hex>``: the same input file always has the same reference (job id while it runs)."""
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", os.path.splitext(os.path.basename(file_name or "video"))[0]).strip("_")
    return f"{(stem or 'input')[:80]}_{sha256_hex[:12]}"


video_ref = input_ref                 # earlier name


def fingerprint(*, entries: list[dict[str, Any]], store: Iterable[Any], screenshots: dict[int, bytes],
                originals: Optional[dict[int, bytes]] = None, roi: Optional[dict[str, Any]] = None) -> str:
    """SHA-256 over everything an analysis stores (no timestamps of the analysis itself): equal -> same results."""
    h = hashlib.sha256()
    h.update(json.dumps({"entries": entries, "store": [str(x) for x in store], "roi": roi}, sort_keys=True,
                        ensure_ascii=False).encode("utf-8"))
    for tag, pics in ((b"S", screenshots), (b"O", originals or {})):
        for idx in sorted(pics):
            h.update(tag + str(idx).encode() + b":" + hashlib.sha256(pics[idx]).digest())
    return h.hexdigest()


def analysis_ref(in_ref: str, fp: str) -> str:
    return f"{in_ref}_{fp[:10]}"


def store_dir(store_key: str) -> str:
    """The store folder: the bare cart number for a ``cart_<N>`` store (as the source folders ``training_bot/<N>/``),
    else the storeKey; a folder name is returned unchanged. Outputs are never filed under ``cart_unassigned``: an analysis whose store cannot be resolved
    from config/store_config.json (not even its ``default_store``) is refused, nothing is stored."""
    if not store_key or store_key.lower() in (UNASSIGNED_DIR, "unassigned"):
        raise DocumentError("no store resolved from config/store_config.json (set a valid default_store); "
                            "nothing was stored")
    if not STORE_DIR_RE.fullmatch(store_key) or store_key in (".", "..", OUTPUT_DIR, IMG_DIR, CSV_DIR):
        raise DocumentError(f"storeKey {store_key!r} cannot be used as an S3 folder name")
    m = CART_KEY_RE.fullmatch(store_key)
    return str(int(m.group(1))) if m else store_key


def day_dir(day: str) -> str:
    return dt.date.fromisoformat(day).strftime("%Y_%m_%d")


def output_dir(t: Target, store_key: str, day: dt.date) -> str:
    """``<prefix>{storeKey}/{MM-YYYY}/{DD-MM-YYYY}/litter-detection/`` of one processing day."""
    return f"{t.prefix}{store_dir(store_key)}/{day:%m-%Y}/{day:%d-%m-%Y}/{OUTPUT_DIR}/"


def folder(t: Target, store_key: str, ref: str, day: Optional[dt.date] = None) -> str:
    """The analysis' picture folder ``<base>img/{analysis_id}/``."""
    if not REF_RE.fullmatch(ref):
        raise DocumentError(f"bad analysis reference {ref!r}")
    return f"{output_dir(t, store_key, day or today())}{IMG_DIR}/{ref}/"


def csv_folder(img_folder: str) -> str:
    """``<base>csv/{analysis_id}/`` of an analysis' picture folder ``<base>img/{analysis_id}/``."""
    return img_of(img_folder, to=CSV_DIR)


def img_of(analysis_folder: str, to: str = IMG_DIR) -> str:
    """The sibling ``img/`` (or ``csv/``) folder of one analysis folder."""
    head, kind, ref, _ = analysis_folder.rsplit("/", 3)
    if kind not in (IMG_DIR, CSV_DIR):
        raise DocumentError(f"{analysis_folder!r} is not an analysis folder")
    return f"{head}/{to}/{ref}/"


def individual_key(folder_key: str, recording_day: str) -> str:
    return f"{folder_key}{day_dir(recording_day)}.csv"


def complete_key(t: Target, store_key: str, export_day: dt.date) -> str:
    return f"{output_dir(t, store_key, export_day)}{CSV_DIR}/{export_day:%Y_%m_%d}_complete.csv"


def parse_individual_key(t: Target, key: str) -> Optional[dict[str, str]]:
    """{store, ref, folder (img/), csv_folder} of a per-analysis CSV key, else None (other objects never match)."""
    if not key.startswith(t.prefix):
        return None
    m = INDIVIDUAL_RE.fullmatch(key[len(t.prefix):])
    if not m or m.group(2) != m.group(5):                # MM of {MM-YYYY} == MM of {DD-MM-YYYY}
        return None
    cf = key.rsplit("/", 1)[0] + "/"
    return {"store": m.group(1), "ref": m.group(7), "folder": img_of(cf), "csv_folder": cf}


def today() -> dt.date:
    return dt.datetime.now(IST).date()


def _guard(t: Target, key: str) -> None:
    if not key.startswith(t.prefix) or ".." in key.split("/"):
        raise DocumentError(f"refusing to write {key!r} outside the prefix {t.prefix!r}")


# ============================================================================================ CSV documents
def parse(text: Optional[str], key: str) -> list[dict[str, Any]]:
    """Rows of a stored document (entries / sourceFiles decoded). Raises on a foreign header or broken JSON."""
    if not text or not text.strip():
        return []
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if reader.fieldnames != COLUMNS:
        raise DocumentError(f"{key} has a different header ({reader.fieldnames}); it is left untouched")
    rows = []
    for n, r in enumerate(reader, start=2):
        try:
            r = dict(r)
            r["entries"] = json.loads(r["entries"] or "[]")
            r["sourceFiles"] = json.loads(r["sourceFiles"] or "[]")
            if not isinstance(r["entries"], list) or not isinstance(r["sourceFiles"], list):
                raise ValueError("entries / sourceFiles must be JSON arrays")
            r["cartId"] = int(r["cartId"]) if str(r["cartId"]).isdigit() else r["cartId"]
            r["parserVersion"] = int(r["parserVersion"]) if str(r["parserVersion"]).isdigit() else r["parserVersion"]
        except (ValueError, TypeError) as exc:
            raise DocumentError(f"{key} line {n} is malformed ({exc}); it is left untouched") from None
        rows.append(r)
    return rows


def _entry_key(e: dict[str, Any]) -> tuple[str, str]:
    return (e.get("sourceFile") or "", e.get("imageName") or "")


def merge_analysis(rows: list[dict[str, Any]], *, store_key: str, cart_id: Any, store_name: str,
                   entries: list[dict[str, Any]], source: dict[str, str], now: str,
                   created_at: Optional[str] = None) -> dict[str, int]:
    """Merge one analysis' entries into the store/day rows (in place), split by recording day.

    An entry is identified by (sourceFile, imageName): absent -> added; identical -> unchanged (retry / repeated
    submission); different -> replaced (reanalysis: the latest analysis counts, never twice). Returns the totals
    {added, replaced, duplicates} (``duplicates`` = unchanged entries)."""
    by_day: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        by_day.setdefault(dc.day_of(e["capturedAt"]), []).append(e)
    out = {"added": 0, "replaced": 0, "duplicates": 0, "sources": 0}
    for day in sorted(by_day):
        row = next((r for r in rows if r["storeKey"] == store_key and r["date"] == dc.day_start(day)), None)
        if row is None:
            stamp = created_at or now
            row = {"storeKey": store_key, "cartId": cart_id, "storeName": store_name, "date": dc.day_start(day),
                   "entries": [], "sourceFiles": [], "parserVersion": dc.PARSER_VERSION, "lastSyncedAt": now,
                   "createdAt": stamp, "updatedAt": stamp}
            rows.append(row)
        at = {_entry_key(e): i for i, e in enumerate(row["entries"])}
        changed = False
        for e in by_day[day]:
            k = _entry_key(e)
            if k not in at:
                at[k] = len(row["entries"])
                row["entries"].append(e)
                out["added"] += 1
                changed = True
            elif row["entries"][at[k]] == e:
                out["duplicates"] += 1
            else:
                row["entries"][at[k]] = e
                out["replaced"] += 1
                changed = True
        # one sourceFiles item per file name (schema rule): a new file with a known name updates that item
        at_src = next((i for i, s in enumerate(row["sourceFiles"]) if s.get("key") == source.get("key")), None)
        if at_src is None:
            row["sourceFiles"].append(source)
            out["sources"] += 1
            changed = True
        elif row["sourceFiles"][at_src].get("etag") != source.get("etag"):
            row["sourceFiles"][at_src] = source
            out["sources"] += 1
            changed = True
        row["lastSyncedAt"] = now
        if changed:
            row["entries"].sort(key=lambda e: (dt.datetime.fromisoformat(e["capturedAt"]), e["cameraId"],
                                               e["imageName"]))
            row["totalEntries"] = len(row["entries"])
            row["parserVersion"] = dc.PARSER_VERSION
            if cart_id or store_name:             # store config may have been filled in since the row was created
                row["cartId"], row["storeName"] = cart_id, store_name
            row["updatedAt"] = now
    rows.sort(key=lambda r: (r["date"], r["storeKey"]))
    return out


merge_video = merge_analysis          # earlier name


def individual_csv(*, store_key: str, cart_id: Any, store_name: str, entries: list[dict[str, Any]],
                   source: dict[str, str], analysed_at: str, synced_at: str) -> str:
    """The individual CSV: only this analysis' entries (one row per store/recording day)."""
    rows: list[dict[str, Any]] = []
    merge_analysis(rows, store_key=store_key, cart_id=cart_id, store_name=store_name, entries=entries, source=source,
                   now=synced_at, created_at=analysed_at)
    for r in rows:
        r["createdAt"] = r["updatedAt"] = analysed_at
        r["lastSyncedAt"] = synced_at
    return dc.to_csv(rows)


# ============================================================================================ writes
def put_once(s3: Any, t: Target, key: str, body: bytes, content_type: str) -> dict[str, Any]:
    """Create ``key`` (never overwrite). Same bytes already there = done (idempotent retry); different = 409."""
    _guard(t, key)
    try:
        return {**s3core.put_new(s3, t.bucket, key, body, content_type), "existed": False}
    except s3core.Exists:
        try:
            s3core.verify(s3, t.bucket, key, len(body), s3core.sha256_b64(body))
        except s3core.S3Error:
            raise DocumentError(f"{key} already exists with different content; it is left untouched") from None
        return {"key": key, "size": len(body), "existed": True}


def put_individual(s3: Any, t: Target, key: str, body: bytes, entries: list[dict[str, Any]]) -> dict[str, Any]:
    """The individual CSV is created once. If it exists, it must hold exactly this analysis' entries."""
    _guard(t, key)
    try:
        return {**s3core.put_new(s3, t.bucket, key, body, "text/csv; charset=utf-8"), "existed": False}
    except s3core.Exists:
        text, _ = s3core.read_text(s3, t.bucket, key)
        stored = [e for r in parse(text, key) for e in r["entries"]]
        if sorted(json.dumps(e, sort_keys=True) for e in stored) != sorted(json.dumps(e, sort_keys=True)
                                                                            for e in entries):
            raise DocumentError(f"{key} already exists with other entries; it is left untouched")
        return {"key": key, "existed": True}


def list_individual(s3: Any, t: Target, store: Optional[str] = None) -> list[str]:
    """Keys of every per-analysis CSV under the prefix (optionally of one store: storeKey or folder name)."""
    store = store_dir(store) if store is not None else None
    out = []
    for k in s3core.list_keys(s3, t.bucket, t.prefix):
        p = parse_individual_key(t, k)
        if p and (store is None or p["store"] == store):
            out.append(k)
    return sorted(out)


def rebuild_rows(s3: Any, t: Target, keys: Optional[Iterable[str]] = None, *, store: Optional[str] = None,
                 exclude: Iterable[str] = (), rows: Optional[list[dict[str, Any]]] = None) -> list[dict[str, Any]]:
    """The cumulative rows rebuilt from the authoritative per-analysis CSVs (on top of ``rows``, if given), merged in
    analysis order (createdAt), so the latest analysis of an input wins exactly as in the live merge."""
    skip = set(exclude)
    docs: list[tuple[str, str, dict[str, Any]]] = []
    for k in keys if keys is not None else list_individual(s3, t, store):
        if k in skip:
            continue
        text, _ = s3core.read_text(s3, t.bucket, k)
        for r in parse(text, k):
            docs.append((r.get("createdAt") or "", k, r))
    rows = rows if rows is not None else []
    for _, _, r in sorted(docs, key=lambda d: (d[0], d[1])):
        src = r["sourceFiles"][0] if r["sourceFiles"] else {"key": "", "etag": "", "lastModified": ""}
        merge_analysis(rows, store_key=r["storeKey"], cart_id=r["cartId"], store_name=r["storeName"],
                       entries=r["entries"], source=src, now=r["lastSyncedAt"] or r["updatedAt"],
                       created_at=r["createdAt"])
    return rows


def previous_complete(s3: Any, t: Target, store: str, day: dt.date) -> Optional[str]:
    """Key of the store's latest complete CSV of a day before ``day`` (None when there is none)."""
    best: Optional[tuple[dt.date, str]] = None
    for k in s3core.list_keys(s3, t.bucket, t.prefix):
        m = COMPLETE_RE.fullmatch(k[len(t.prefix):]) if k.startswith(t.prefix) else None
        if not m or m.group(1) != store:
            continue
        d = dt.date(int(m.group(7)), int(m.group(8)), int(m.group(9)))
        if d < day and (best is None or d > best[0]):
            best = (d, k)
    return best[1] if best else None


def new_day_rows(s3: Any, t: Target, store: str, day: dt.date, exclude: Iterable[str] = ()) -> list[dict[str, Any]]:
    """Rows of a store's complete CSV for a day that has none yet: the store's previous complete CSV (so every record
    ever merged - including consolidated legacy records without a per-analysis CSV - is carried forward), then the
    per-analysis CSVs replayed in analysis order (the latest analysis of an input wins)."""
    prev = previous_complete(s3, t, store, day)
    rows = parse(s3core.read_text(s3, t.bucket, prev)[0], prev) if prev else []
    return rebuild_rows(s3, t, store=store, exclude=exclude, rows=rows)


def update_complete(s3: Any, t: Target, *, store_key: str, cart_id: Any, store_name: str,
                    entries: list[dict[str, Any]], source: dict[str, str], now: Optional[str] = None,
                    export_day: Optional[dt.date] = None, exclude: Iterable[str] = ()) -> dict[str, Any]:
    """Merge one analysis into the store's complete CSV of the export day (created from the store's per-analysis
    CSVs - except ``exclude``, this analysis' own - when it does not exist yet)."""
    day = export_day or today()
    key = complete_key(t, store_key, day)
    _guard(t, key)
    for attempt in range(RETRIES):
        stamp = now or dc.now_iso()
        text, etag = s3core.read_text(s3, t.bucket, key)
        if etag is None:
            rows = new_day_rows(s3, t, store_dir(store_key), day, exclude=exclude)
            created_from = "per-analysis CSVs"
        else:
            rows = parse(text, key)
            created_from = None
        res = merge_analysis(rows, store_key=store_key, cart_id=cart_id, store_name=store_name, entries=entries,
                             source=source, now=stamp)
        total = sum(len(r["entries"]) for r in rows)
        if not (res["added"] or res["replaced"] or res["sources"]) and etag is not None:
            return {"key": key, "written": False, **res, "totalEntries": total}
        body = dc.to_csv(rows).encode("utf-8")
        cond = {"IfMatch": etag} if etag else {"IfNoneMatch": "*"}
        try:
            put = s3core._put(s3, t.bucket, key, body, len(body), s3core.sha256_b64(body),
                              "text/csv; charset=utf-8", **cond)
        except s3core.Exists:
            put = None
        except Exception as exc:  # noqa: BLE001
            if not (s3core._is_precondition(exc) or s3core._is_conflict(exc)):
                raise
            put = None
        if put is not None:
            back, _ = s3core.read_text(s3, t.bucket, key)
            stored = [json.dumps(e, sort_keys=True) for r in parse(back, key) for e in r["entries"]]
            if any(json.dumps(e, sort_keys=True) not in stored for e in entries):
                raise DocumentError(f"{key}: read-back does not contain the new entries")
            return {"key": key, "written": True, **res, "totalEntries": total, "attempts": attempt + 1,
                    **({"created_from": created_from} if created_from else {})}
        time.sleep(min(2.0, 0.1 * (attempt + 1)) * (0.5 + random.random()))
    raise DocumentError(f"{key}: gave up after {RETRIES} conflicting writers; nothing was overwritten")


def store_dirs(s3: Any, t: Target) -> list[str]:
    return sorted({parse_individual_key(t, k)["store"] for k in list_individual(s3, t)})


def complete_text(s3: Any, t: Target, stores: Iterable[str] = ()) -> tuple[str, str, int]:
    """(file name, csv text, entries) of today's complete CSV over every store folder (+ ``stores``); a store's file
    that does not exist yet is created from its per-analysis CSVs first."""
    day = today()
    rows: list[dict[str, Any]] = []
    for store in sorted(set(store_dirs(s3, t)) | {store_dir(s) for s in stores}):
        key = complete_key(t, store, day)
        text, etag = s3core.read_text(s3, t.bucket, key)
        if etag is None:
            built = new_day_rows(s3, t, store, day)
            if built:
                body = dc.to_csv(built).encode("utf-8")
                try:
                    s3core._put(s3, t.bucket, key, body, len(body), s3core.sha256_b64(body),
                                "text/csv; charset=utf-8", IfNoneMatch="*")
                except s3core.Exists:
                    built = parse(s3core.read_text(s3, t.bucket, key)[0], key)
            rows.extend(built)
        else:
            rows.extend(parse(text, key))
    rows.sort(key=lambda r: (r["date"], r["storeKey"]))
    return f"{day:%Y_%m_%d}_complete.csv", dc.to_csv(rows), sum(len(r["entries"]) for r in rows)


def persist_analysis(s3: Any, t: Target, *, ref: str, store_key: str, cart_id: Any, store_name: str,
                     entries: list[dict[str, Any]], source: dict[str, str], screenshots: dict[int, bytes],
                     analysed_at: str, originals: Optional[dict[int, bytes]] = None,
                     roi: Optional[dict[str, Any]] = None, day: Optional[dt.date] = None,
                     report_csv: Optional[str] = None) -> dict[str, Any]:
    """Pictures (+ originals, roi.json) in ``img/{analysis_id}/``, report.csv + individual CSV in ``csv/{analysis_id}/``,
    then the complete CSV in ``csv/`` - all under the store's ``litter-detection`` folder of the processing day. Raises
    unless all of them are stored and verified."""
    if not entries:
        raise DocumentError("no entries to store")
    day = day or today()                          # one processing day for the folder and the complete CSV
    fkey = folder(t, store_key, ref, day)
    ckey = csv_folder(fkey)
    shots = [put_once(s3, t, fkey + SCREENSHOT.format(idx), jpg, "image/jpeg")
             for idx, jpg in sorted(screenshots.items())]
    origs = [put_once(s3, t, fkey + ORIGINAL.format(idx), jpg, "image/jpeg")
             for idx, jpg in sorted((originals or {}).items())]
    roi_key = None
    if roi is not None:
        roi_key = fkey + ROI_JSON
        put_once(s3, t, roi_key, json.dumps(roi, sort_keys=True, indent=1).encode("utf-8"), "application/json")
    report_key = None
    if report_csv is not None:
        report_key = ckey + REPORT_CSV
        put_once(s3, t, report_key, report_csv.encode("utf-8"), "text/csv; charset=utf-8")
    ikey = individual_key(ckey, min(dc.day_of(e["capturedAt"]) for e in entries))
    now = dc.now_iso()
    body = individual_csv(store_key=store_key, cart_id=cart_id, store_name=store_name, entries=entries,
                          source=source, analysed_at=analysed_at, synced_at=now).encode("utf-8")
    ind = put_individual(s3, t, ikey, body, entries)
    comp = update_complete(s3, t, store_key=store_key, cart_id=cart_id, store_name=store_name, entries=entries,
                           source=source, now=now, export_day=day, exclude=[ikey])
    return {"folder": fkey, "csv_folder": ckey, "screenshots": [s["key"] for s in shots], "originals": [o["key"] for o in origs],
            "roi_json": roi_key, "report_csv": report_key, "individual_csv": ikey,
            "individual_existed": ind["existed"], "complete": comp}


persist_video = persist_analysis      # earlier name


def sha256_hex(path: Any) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
