"""S3 persistence of the analysis outputs - the only permanent storage of the application.

Layout (``LDM_S3_PREFIX`` = optional root, e.g. ``detection/``; ``{MM-YYYY}/{DD-MM-YYYY}`` = the analysis day, India
time - the source folder's day for an S3 input; ``{cart}`` = the cart number of a ``cart_<N>`` store (``54``), else the
storeKey; ``<base>`` = ``<prefix>{MM-YYYY}/{DD-MM-YYYY}/{cart}/litter-detection/`` - the same month / day / cart order
as the source folders ``training_bot/{MM-YYYY}/{DD-MM-YYYY}/{cart}/``), e.g.
``s3://ai-training-bot/detection/12-2026/08-12-2026/54/litter-detection/`` - flat, no sub-folders::

    <base>{analysis_id}_screenshot_01.jpg ..   annotated pictures (video: one per moment, image: 1)
    <base>YYYY_MM_DD.csv                       ONE CSV of the folder: one row per processed image / screenshot

The day CSV (``DAY_COLUMNS``)::

    cart_id,camera_id,timestamp,image_name,litter_class,confidence_score,detection_status,remark
    54,,2026-12-09 15:32:06,counter_f9863df608be4571.jpg,,,clean,no litter detected by the model; ...

``timestamp`` = capture time (India time); ``image_name`` = the image's file name (a video screenshot:
``<video file>_s<N>.jpg``). It is read back into the store/day rows the rest of the service uses; a day CSV written
earlier in the 11-column format is still read and converted on its next write.

The cumulative ``YYYY_MM_DD_complete.csv`` (every day, every store) is built on demand (GET
/api/v1/reports/complete.csv), not stored. Results of the earlier layouts - ``<base>img/{analysis_id}/`` +
``<base>csv/{analysis_id}/``, and one ``<base>{analysis_id}.csv`` per analysis - are still read, and so are results
stored under the earlier store-first order ``<prefix>{cart}/{MM-YYYY}/{DD-MM-YYYY}/litter-detection/`` (never written).

* ``storeKey`` = the resolved store of config/store_config.json (``cart_unassigned`` is refused).
* ``YYYY_MM_DD`` of the day CSV = the day of its folder; of the complete CSV = the processing (export) day.
* ``analysis_id`` = ``<file stem>_<12 hex of the input's SHA-256>_<10 hex of the analysis fingerprint>``. The
  fingerprint covers the entries, the store, the ROI and the bytes of every stored picture, so a RETRY of the same
  analysis (same input, same results) writes the same pictures; a REANALYSIS with changed results gets new pictures.
* The CSVs use the 11-column store/day document schema (backend/services/daily_csv.py): one row per store and recording
  day, ``entries`` merged inside that row, ``sourceFiles`` one item per input file.

Write rules:
* pictures are created with ``If-None-Match: *``. On a retry an object that already holds the same bytes counts as
  done; different bytes are refused (409).
* the day CSV is read -> validated -> merged -> written with ``If-Match`` on the ETag that was read (or
  ``If-None-Match: *`` when it is created); a conflict re-reads and merges again. The entries of an input file
  (sourceFile) are those of its LATEST analysis: a retry changes nothing, a reanalysis replaces them (never twice).
* every write carries its SHA-256 and is verified; the day CSV is read back and checked for the new entries.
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
_MONTH = r"(?P<mm>\d{2})-(?P<my>\d{4})"
_DAY = r"(?P<dd>\d{2})-(?P<dm>\d{2})-(?P<dy>\d{4})"
_STORE = r"(?P<store>[A-Za-z0-9._-]{1,64})"
_REF = r"(?P<ref>[A-Za-z0-9_-]{1,120})"
_FILEDAY = r"(?P<fy>\d{4})_(?P<fm>\d{2})_(?P<fd>\d{2})"
# Store/day part of a results key: the current layout {MM-YYYY}/{DD-MM-YYYY}/{store} (written), then the earlier
# {store}/{MM-YYYY}/{DD-MM-YYYY} (results stored before the change; read only). The two never match the same key.
_LAYOUTS = (f"{_MONTH}/{_DAY}/{_STORE}", f"{_STORE}/{_MONTH}/{_DAY}")


def _layout_res(tail: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(rf"^{base}/{OUTPUT_DIR}/{tail}$") for base in _LAYOUTS)


INDIVIDUAL_RE = _layout_res(rf"{_REF}\.csv")                                     # flat per-analysis layout
LEGACY_INDIVIDUAL_RE = _layout_res(rf"{CSV_DIR}/{_REF}/\d{{4}}_\d{{2}}_\d{{2}}\.csv")   # earlier img/ + csv/ (read only)
DAY_CSV_RE = _layout_res(rf"{_FILEDAY}\.csv")                                    # one per folder
SHOT_NAME_RE = re.compile(r"^([A-Za-z0-9_-]{1,120})_screenshot_\d{2}\.jpg$")
# the day CSV: one row per processed image (a video: per screenshot)
DAY_COLUMNS = ["cart_id", "camera_id", "timestamp", "image_name", "litter_class", "confidence_score",
               "detection_status", "remark"]
VIDEO_SHOT_RE = re.compile(r"^(.+\.(?:avi|m4v|mkv|mov|mp4|webm|bmp|jpeg|jpg|png|webp))_s(\d+)\.jpg$",
                           re.IGNORECASE)          # <file>_s<N>.jpg: screenshot N of a video (or of an image, N > 1)
IMAGE_SUFFIXES = (".bmp", ".jpeg", ".jpg", ".png", ".webp")
_FOLDER_STORE_RES = (re.compile(rf"\d{{2}}-\d{{4}}/\d{{2}}-\d{{2}}-\d{{4}}/([^/]+)/{OUTPUT_DIR}/[^/]+$"),  # current
                     re.compile(rf"([^/]+)/\d{{2}}-\d{{4}}/\d{{2}}-\d{{2}}-\d{{4}}/{OUTPUT_DIR}/[^/]+$"))  # earlier
COMPLETE_RE = _layout_res(rf"{CSV_DIR}/{_FILEDAY}_complete\.csv")


def _match(patterns: Iterable[re.Pattern[str]], rel: str) -> Optional[dict[str, str]]:
    """Groups of the first layout that matches ``rel`` and whose month folder is its day folder's month, else None."""
    for p in patterns:
        m = p.fullmatch(rel)
        if m:
            g = m.groupdict()
            return g if (g["mm"], g["my"]) == (g["dm"], g["dy"]) else None
    return None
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
    """The store folder: the bare cart number for a ``cart_<N>`` store (as the source folders
    ``training_bot/{MM-YYYY}/{DD-MM-YYYY}/<N>/``),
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
    """``<prefix>{MM-YYYY}/{DD-MM-YYYY}/{store}/litter-detection/`` of one processing day."""
    return f"{t.prefix}{day:%m-%Y}/{day:%d-%m-%Y}/{store_dir(store_key)}/{OUTPUT_DIR}/"


def folder(t: Target, store_key: str, ref: str, day: Optional[dt.date] = None) -> str:
    """Key prefix of the analysis' pictures, ``<base>{analysis_id}_`` (+ ``screenshot_01.jpg``)."""
    if not REF_RE.fullmatch(ref) or ref.endswith("_complete"):
        raise DocumentError(f"bad analysis reference {ref!r}")
    return f"{output_dir(t, store_key, day or today())}{ref}_"


def analysis_csv_key(picture_prefix: str) -> str:
    """``<base>{analysis_id}.csv`` of the picture prefix ``<base>{analysis_id}_``."""
    return f"{picture_prefix[:-1]}.csv"


def img_of(analysis_folder: str, to: str = IMG_DIR) -> str:
    """The sibling ``img/`` (or ``csv/``) folder of one analysis folder of the earlier layout."""
    head, kind, ref, _ = analysis_folder.rsplit("/", 3)
    if kind not in (IMG_DIR, CSV_DIR):
        raise DocumentError(f"{analysis_folder!r} is not an analysis folder")
    return f"{head}/{to}/{ref}/"


def day_csv_key(t: Target, store_key: str, day: dt.date) -> str:
    """``<base>YYYY_MM_DD.csv``: the one CSV of a store's day folder."""
    return f"{output_dir(t, store_key, day)}{day:%Y_%m_%d}.csv"


def parse_day_key(t: Target, key: str) -> Optional[dict[str, Any]]:
    """{store, base, day} of a day CSV key, else None."""
    if not key.startswith(t.prefix):
        return None
    g = _match(DAY_CSV_RE, key[len(t.prefix):])
    if not g or (g["fy"], g["fm"], g["fd"]) != (g["dy"], g["dm"], g["dd"]):
        return None                                     # the file's date must be its folder's day
    return {"store": g["store"], "base": key.rsplit("/", 1)[0] + "/",
            "day": dt.date(int(g["fy"]), int(g["fm"]), int(g["fd"]))}


def complete_key(t: Target, store_key: str, export_day: dt.date) -> str:
    return f"{output_dir(t, store_key, export_day)}{CSV_DIR}/{export_day:%Y_%m_%d}_complete.csv"


def parse_individual_key(t: Target, key: str) -> Optional[dict[str, Any]]:
    """{store, ref, folder, csv_folder} of a per-analysis CSV key, else None (other objects never match).
    ``folder`` = the key prefix of the analysis' pictures (``<base>{ref}_``, earlier layout ``<base>img/{ref}/``);
    ``csv_folder`` = the earlier layout's ``<base>csv/{ref}/`` (None in the flat layout)."""
    if not key.startswith(t.prefix):
        return None
    rel = key[len(t.prefix):]
    if any(p.fullmatch(rel) for p in DAY_CSV_RE):
        return None                                     # the day CSV, not one analysis
    g = _match(INDIVIDUAL_RE, rel)
    if g and not g["ref"].endswith("_complete"):
        return {"store": g["store"], "ref": g["ref"], "folder": key[:-len(".csv")] + "_", "csv_folder": None}
    g = _match(LEGACY_INDIVIDUAL_RE, rel)
    if not g:
        return None
    cf = key.rsplit("/", 1)[0] + "/"
    return {"store": g["store"], "ref": g["ref"], "folder": img_of(cf), "csv_folder": cf}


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
    if reader.fieldnames == DAY_COLUMNS:
        return parse_day(reader, key)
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


# ---------------------------------------------------------------- the day CSV (one row per image / screenshot)
def _plain(v: Any) -> str:
    return "" if v is None else str(v)


def canonical_entry(e: dict[str, Any]) -> dict[str, Any]:
    """An entry exactly as it reads back from the day CSV (image name, text fields, no store name)."""
    src = _plain(e.get("sourceFile"))
    m = re.search(r"_s(\d+)\.jpg$", _plain(e.get("imageName")))
    n = int(m.group(1)) if m else 1
    if src.lower().endswith(IMAGE_SUFFIXES) and n == 1:
        name = src                                           # an image: its own file name
    else:
        name = f"{src}_s{n}.jpg"                             # a video screenshot
    return {"capturedAt": _plain(e.get("capturedAt")), "cameraId": _plain(e.get("cameraId")), "imageName": name,
            "litterClass": _plain(e.get("litterClass")), "confidenceScore": _plain(e.get("confidenceScore")),
            "detectionStatus": _plain(e.get("detectionStatus")), "remark": _plain(e.get("remark")), "storeName": "",
            "sourceFile": src}


def _regroup(items: list[tuple[str, Any, dict[str, Any]]]) -> list[dict[str, Any]]:
    """(storeKey, cartId, canonical entry) -> store / recording-day rows."""
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for store_key, cart_id, e in items:
        day = dc.day_of(e["capturedAt"])
        r = rows.setdefault((store_key, day), {
            "storeKey": store_key, "cartId": cart_id, "storeName": "", "date": dc.day_start(day), "entries": [],
            "totalEntries": 0, "sourceFiles": [], "parserVersion": dc.PARSER_VERSION, "lastSyncedAt": "",
            "createdAt": "", "updatedAt": ""})
        r["entries"].append(e)
        if all(x["key"] != e["sourceFile"] for x in r["sourceFiles"]):
            r["sourceFiles"].append({"key": e["sourceFile"], "etag": "", "lastModified": ""})
    for r in rows.values():
        r["totalEntries"] = len(r["entries"])
    return sorted(rows.values(), key=lambda r: (r["date"], r["storeKey"]))


def canonical_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows of any stored format, as they read back from the day CSV."""
    return _regroup([(r["storeKey"], r["cartId"], canonical_entry(e)) for r in rows for e in r["entries"]])


def _unsafe(v: str) -> str:
    """Undo the spreadsheet-safety quote of csv_safety.safe_cell."""
    return v[1:] if v.startswith("'") and v[1:].startswith(("=", "+", "-", "@", "\t", "\r")) else v


def parse_day(reader: Any, key: str) -> list[dict[str, Any]]:
    """Store / recording-day rows of a day CSV (``DAY_COLUMNS``)."""
    m = next((m for p in _FOLDER_STORE_RES if (m := p.search(key))), None)
    folder_store = m.group(1) if m else ""
    items = []
    for n, r in enumerate(reader, start=2):
        try:
            r = {k: _unsafe(v or "") for k, v in r.items() if k is not None}
            ts = dt.datetime.strptime(r["timestamp"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST)
            name = r["image_name"]
            if not name:
                raise ValueError("image_name is empty")
        except (ValueError, TypeError, KeyError) as exc:
            raise DocumentError(f"{key} line {n} is malformed ({exc}); it is left untouched") from None
        v = VIDEO_SHOT_RE.fullmatch(name)
        cart = r["cart_id"]
        if folder_store and not folder_store.isdigit():
            store_key = folder_store                         # a store folder that is not a bare cart number
        else:
            store_key = f"cart_{int(cart or folder_store)}" if (cart or folder_store).isdigit() else folder_store
        items.append((store_key, int(cart) if cart.isdigit() else cart, {
            "capturedAt": dc.iso(ts), "cameraId": r["camera_id"], "imageName": name,
            "litterClass": r["litter_class"], "confidenceScore": r["confidence_score"],
            "detectionStatus": r["detection_status"], "remark": r["remark"], "storeName": "",
            "sourceFile": v.group(1) if v else name}))
    return _regroup(items)


def day_to_csv(rows: Iterable[dict[str, Any]]) -> str:
    """The day CSV: one row per image / screenshot, in capture order."""
    from backend.core.csv_safety import safe_row
    lines = sorted(((r, e) for r in rows for e in r["entries"]),
                   key=lambda x: (x[1]["capturedAt"], x[1]["imageName"], x[1]["sourceFile"]))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=DAY_COLUMNS, quoting=csv.QUOTE_MINIMAL, lineterminator="\r\n")
    w.writeheader()
    for r, e in lines:
        ts = dt.datetime.fromisoformat(e["capturedAt"]).astimezone(IST).strftime("%Y-%m-%d %H:%M:%S")
        w.writerow(safe_row({"cart_id": _plain(r.get("cartId")), "camera_id": e["cameraId"], "timestamp": ts,
                             "image_name": e["imageName"], "litter_class": e["litterClass"],
                             "confidence_score": e["confidenceScore"], "detection_status": e["detectionStatus"],
                             "remark": e["remark"]}))
    return buf.getvalue()


def _entry_key(e: dict[str, Any]) -> tuple[str, str]:
    return (e.get("sourceFile") or "", e.get("imageName") or "")


def merge_analysis(rows: list[dict[str, Any]], *, store_key: str, cart_id: Any, store_name: str,
                   entries: list[dict[str, Any]], source: dict[str, str], now: str,
                   created_at: Optional[str] = None, replace_source: bool = False) -> dict[str, int]:
    """Merge one analysis' entries into the store/day rows (in place), split by recording day.

    An entry is identified by (sourceFile, imageName): absent -> added; identical -> unchanged (retry / repeated
    submission); different -> replaced (reanalysis: the latest analysis counts, never twice). Returns the totals
    {added, replaced, duplicates} (``duplicates`` = unchanged entries)."""
    by_day: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        by_day.setdefault(dc.day_of(e["capturedAt"]), []).append(e)
    out = {"added": 0, "replaced": 0, "duplicates": 0, "sources": 0, "removed": 0}
    if replace_source:              # ``replace_source``: the input's earlier entries not in this analysis are dropped
        names = {e.get("sourceFile") or "" for e in entries}
        keep = {_entry_key(e) for e in entries}
        for row in [r for r in rows if r["storeKey"] == store_key]:
            stale = [e for e in row["entries"] if (e.get("sourceFile") or "") in names and _entry_key(e) not in keep]
            if not stale:
                continue
            row["entries"] = [e for e in row["entries"] if e not in stale]
            out["removed"] += len(stale)
            have = {e.get("sourceFile") or "" for e in row["entries"]}
            row["sourceFiles"] = [x for x in row["sourceFiles"] if x.get("key") in have or x.get("key") not in names]
            row["totalEntries"], row["updatedAt"] = len(row["entries"]), now
            if not row["entries"]:
                rows.remove(row)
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


def split_by_source(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The rows of a day CSV split per input file: {sourceFile: rows holding only its entries / sourceFiles item}."""
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by: dict[str, list[dict[str, Any]]] = {}
        for e in r["entries"]:
            by.setdefault(e.get("sourceFile") or "", []).append(e)
        for src, es in by.items():
            out.setdefault(src, []).append({**r, "entries": es, "totalEntries": len(es),
                                            "sourceFiles": [x for x in r["sourceFiles"] if x.get("key") == src]})
    return out


def ref_for_source(source_file: str, pictures: dict[str, str], etag: str = "") -> str:
    """The analysis id of an input file in a day folder: its latest ``{analysis_id}_screenshot_0N.jpg`` (``pictures`` =
    {analysis_id: last modified} of the folder), else (no picture stored, e.g. every screenshot an error) an id made
    from the file name and its ETag."""
    head = input_ref(source_file, "")
    own = re.compile(re.escape(head) + r"[0-9a-f]{12}_[0-9a-f]{10}")
    hits = sorted((m, r) for r, m in pictures.items() if own.fullmatch(r))
    if hits:
        return hits[-1][1]
    tag = re.sub(r"[^0-9a-f]", "", (etag or "").lower())
    return f"{head}{(tag + '0' * 12)[:12]}_{'0' * 10}"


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
        g = _match(COMPLETE_RE, k[len(t.prefix):]) if k.startswith(t.prefix) else None
        if not g or g["store"] != store:
            continue
        d = dt.date(int(g["fy"]), int(g["fm"]), int(g["fd"]))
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


def update_day_csv(s3: Any, t: Target, key: str, *, store_key: str, cart_id: Any, store_name: str,
                   entries: list[dict[str, Any]], source: dict[str, str], now: Optional[str] = None,
                   created_at: Optional[str] = None, rewrite: bool = False) -> dict[str, Any]:
    """Merge one analysis into the day CSV ``key`` (created when absent): the input file's entries become exactly this
    analysis' entries. Conditional write (If-Match / If-None-Match), re-read and re-merged on a conflict."""
    _guard(t, key)
    entries = [canonical_entry(e) for e in entries]               # exactly as they read back from the day CSV
    source = {"key": source.get("key", ""), "etag": "", "lastModified": ""}
    for attempt in range(RETRIES):
        stamp = now or dc.now_iso()
        text, etag = s3core.read_text(s3, t.bucket, key)
        head = (text or "").lstrip("﻿").split("\n", 1)[0].strip()
        old_format = etag is not None and bool(head) and head != ",".join(DAY_COLUMNS)   # converted on this write
        rows = canonical_rows(parse(text, key)) if etag is not None else []
        res = merge_analysis(rows, store_key=store_key, cart_id=cart_id, store_name="", entries=entries,
                             source=source, now=stamp, created_at=created_at, replace_source=True)
        total = sum(len(r["entries"]) for r in rows)
        changed = res["added"] or res["replaced"] or res["sources"] or res["removed"] or old_format
        if not changed and etag is not None and not rewrite:     # ``rewrite``: written again even when unchanged
            return {"key": key, "written": False, **res, "totalEntries": total}
        body = day_to_csv(rows).encode("utf-8")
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
            return {"key": key, "written": True, **res, "totalEntries": total, "attempts": attempt + 1}
        time.sleep(min(2.0, 0.1 * (attempt + 1)) * (0.5 + random.random()))
    raise DocumentError(f"{key}: gave up after {RETRIES} conflicting writers; nothing was overwritten")


def list_day_csvs(s3: Any, t: Target, store: Optional[str] = None) -> list[str]:
    """Keys of every day CSV under the prefix (optionally of one store), oldest day first."""
    store = store_dir(store) if store is not None else None
    found = [(p["day"], k) for k in s3core.list_keys(s3, t.bucket, t.prefix)
             if (p := parse_day_key(t, k)) and (store is None or p["store"] == store)]
    return [k for _, k in sorted(found)]


def merge_rows(into: list[dict[str, Any]], rows: list[dict[str, Any]], *, replace_source: bool = False) -> None:
    """Merge stored rows into ``into``, one input file at a time."""
    for src, sub in split_by_source(rows).items():
        for r in sub:
            merge_analysis(into, store_key=r["storeKey"], cart_id=r["cartId"], store_name=r["storeName"],
                           entries=r["entries"],
                           source=(r["sourceFiles"] or [{"key": src, "etag": "", "lastModified": ""}])[0],
                           now=r["lastSyncedAt"] or r["updatedAt"], created_at=r["createdAt"],
                           replace_source=replace_source)


def store_dirs(s3: Any, t: Target) -> list[str]:
    stores = {parse_individual_key(t, k)["store"] for k in list_individual(s3, t)}
    return sorted(stores | {parse_day_key(t, k)["store"] for k in list_day_csvs(s3, t)})


def complete_text(s3: Any, t: Target, stores: Iterable[str] = ()) -> tuple[str, str, int]:
    """(file name, csv text, entries) of today's complete CSV over every store folder (+ ``stores``), built on demand
    (nothing is written): the store's latest complete CSV stored by the earlier layout (up to today), then every
    per-analysis CSV of the earlier layouts in analysis order, then every day CSV, oldest day first (the latest
    analysis of an input file wins)."""
    day = today()
    rows: list[dict[str, Any]] = []
    for store in sorted(set(store_dirs(s3, t)) | {store_dir(s) for s in stores}):
        own = new_day_rows(s3, t, store, day + dt.timedelta(days=1))          # "before tomorrow" = up to today
        for k in list_day_csvs(s3, t, store):
            merge_rows(own, parse(s3core.read_text(s3, t.bucket, k)[0], k), replace_source=True)
        rows.extend(own)
    rows.sort(key=lambda r: (r["date"], r["storeKey"]))
    return f"{day:%Y_%m_%d}_complete.csv", dc.to_csv(rows), sum(len(r["entries"]) for r in rows)


def persist_analysis(s3: Any, t: Target, *, ref: str, store_key: str, cart_id: Any, store_name: str,
                     entries: list[dict[str, Any]], source: dict[str, str], screenshots: dict[int, bytes],
                     analysed_at: str, day: Optional[dt.date] = None, rewrite_csv: bool = False,
                     **_ignored: Any) -> dict[str, Any]:
    """The annotated pictures ``<base>{analysis_id}_screenshot_0N.jpg``, then the analysis merged into the folder's one
    CSV ``<base>YYYY_MM_DD.csv`` (all processed images of the day). Raises unless all of it is stored and verified.
    (``originals``, ``roi``, ``report_csv`` of earlier callers are accepted and not stored.)"""
    if not entries:
        raise DocumentError("no entries to store")
    day = day or today()
    fkey = folder(t, store_key, ref, day)
    shots = [put_once(s3, t, fkey + SCREENSHOT.format(idx), jpg, "image/jpeg")
             for idx, jpg in sorted(screenshots.items())]
    key = day_csv_key(t, store_key, day)
    res = update_day_csv(s3, t, key, store_key=store_key, cart_id=cart_id, store_name=store_name, entries=entries,
                         source=source, now=dc.now_iso(), created_at=analysed_at, rewrite=rewrite_csv)
    return {"base": output_dir(t, store_key, day), "folder": fkey, "csv_folder": None,
            "screenshots": [x["key"] for x in shots], "originals": [], "roi_json": None, "report_csv": None,
            "individual_csv": key, "individual_existed": not res["written"], "entries": len(entries),
            "day_csv": res}


persist_video = persist_analysis      # earlier name


def remove_previous(s3: Any, t: Target, *, store_key: str, day: dt.date, file_name: str, keep: str) -> list[str]:
    """Delete the pictures of EARLIER analyses of the same source file (same name) in the same store / day folder:
    ``<base><stem>_<sha12>_<fp10>_screenshot_0N.jpg`` (and a ``.csv`` of the earlier per-analysis layout) whose
    analysis id is not ``keep``, the analysis just stored and verified (the day CSV already holds only its entries). Used for S3 inputs, whose cart / day / file name identify the file, so a re-run
    overwrites the earlier result instead of adding a second one. Returns the deleted keys."""
    base = output_dir(t, store_key, day)
    head = base + input_ref(file_name, "")
    own = re.compile(r"[0-9a-f]{12}_[0-9a-f]{10}(?:_" + SCREENSHOT.replace("{:02d}", r"\d{2}").replace(".", r"\.")
                     + r"|\.csv)")
    gone = []
    for k in s3core.list_keys(s3, t.bucket, head):
        if not own.fullmatch(k[len(head):]) or k.startswith(f"{base}{keep}_"):
            continue                    # (a per-analysis .csv is obsolete - the day CSV holds the result - so it goes too)
        _guard(t, k)
        s3.delete_object(Bucket=t.bucket, Key=k)
        gone.append(k)
    return gone


def sha256_hex(path: Any) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
