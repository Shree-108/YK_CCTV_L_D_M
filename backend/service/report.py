"""Validated results -> the standard CSV report, the dashboard statistics and the litter alerts (owner brief 2026-12-06).

All three are built from the SAME screenshot records (the stored per-analysis entries), so they always agree with
the annotated screenshots:

* outcome per screenshot: ``litter_detected`` -> LITTER_DETECTED, ``clean`` -> NO_LITTER_DETECTED,
  ``view_blocked`` -> ERROR (an operational error: not analysed; never counted as clean or as litter)
* validated objects: the remark's ``N litter object(s): class score, ...`` list (written from validated boxes only;
  the top class / score columns as a fallback)

Standard CSV report - exactly these columns, one row per validated litter object, one NO_LITTER_DETECTED row (empty
class and score) per clean screenshot, nothing for screenshots with an operational error::

    store_id,camera_id,timestamp,litter_class,confidence_score,detection_status

``timestamp`` is the recording / capture time (India time, ISO 8601). When no recording time is known the analysis
date is given as a DATE only (``YYYY-MM-DD``) - a time of day is never invented.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import re
from collections import Counter, defaultdict
from typing import Any, Iterable, Optional

from backend.core.csv_safety import safe_row

REPORT_COLUMNS = ["store_id", "camera_id", "timestamp", "litter_class", "confidence_score", "detection_status"]
LITTER, CLEAN, ERROR = "LITTER_DETECTED", "NO_LITTER_DETECTED", "ERROR"
STATUS_OUT = {LITTER: "LITTER_DETECTED", CLEAN: "NO_LITTER_DETECTED"}
NOT_RECORDING_TIME = "NOT a recording timestamp"
_OBJ_RE = re.compile(r"^\s*\d+ litter objects?: ([^;]+)")
_ITEM_RE = re.compile(r"([a-z_]+) (\d+(?:\.\d+)?)")
IMAGE_EXT = (".bmp", ".jpeg", ".jpg", ".png", ".webp")


def outcome_of(e: dict[str, Any]) -> str:
    return {"litter_detected": LITTER, "clean": CLEAN}.get(e.get("detectionStatus", ""), ERROR)


def objects_of(e: dict[str, Any]) -> list[tuple[str, float]]:
    """Validated litter objects of one screenshot entry: [(class, score 0-100)], highest first."""
    if outcome_of(e) != LITTER:
        return []
    m = _OBJ_RE.match(e.get("remark") or "")
    items = [(c, float(s)) for c, s in _ITEM_RE.findall(m.group(1))] if m else []
    if not items and e.get("litterClass"):
        items = [(e["litterClass"], float(e.get("confidenceScore") or 0))]
    return sorted(items, key=lambda x: -x[1])


def error_of(e: dict[str, Any]) -> str:
    if outcome_of(e) != ERROR:
        return ""
    r = (e.get("remark") or "").split(";")[0]
    return r[len("view blocked: "):] if r.startswith("view blocked: ") else r


def timestamp_of(e: dict[str, Any]) -> str:
    t = e.get("capturedAt") or ""
    return t[:10] if NOT_RECORDING_TIME in (e.get("remark") or "") else t


def screenshot_idx(e: dict[str, Any]) -> int:
    if (e.get("sourceFile") or "").lower().endswith(IMAGE_EXT):
        return 1
    m = re.search(r"_s(\d+)\.jpg$", e.get("imageName") or "")
    return int(m.group(1)) if m else 1


def record(ref: str, row: dict[str, Any], e: dict[str, Any]) -> dict[str, Any]:
    """One screenshot record (the unit of the report, dashboard and alerts)."""
    return {"analysis_id": ref, "idx": screenshot_idx(e), "store_id": row.get("storeKey") or "",
            "camera_id": e.get("cameraId") or "", "timestamp": timestamp_of(e),
            "day": (e.get("capturedAt") or "")[:10], "source_file": e.get("sourceFile") or "",
            "image_name": e.get("imageName") or "", "outcome": outcome_of(e), "objects": objects_of(e),
            "error": error_of(e), "created_at": row.get("createdAt") or ""}


def latest_records(data: Iterable[tuple[str, str, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    """Screenshot records of every stored analysis; a reanalysed input counts once - the latest analysis wins (the
    rule of the complete CSV)."""
    best: dict[tuple[str, str, str], tuple[tuple[str, str], dict[str, Any]]] = {}
    for ref, _key, rows in data:
        for r in rows:
            for e in r.get("entries") or []:
                k = (r.get("storeKey") or "", e.get("sourceFile") or "", e.get("imageName") or "")
                stamp = (r.get("createdAt") or "", ref)
                if k not in best or stamp > best[k][0]:
                    best[k] = (stamp, record(ref, r, e))
    out = [v[1] for v in best.values()]
    out.sort(key=lambda x: (x["timestamp"], x["analysis_id"], x["idx"]), reverse=True)
    return out


def select(recs: Iterable[dict[str, Any]], *, store: Optional[str] = None, camera: Optional[str] = None,
           date_from: Optional[str] = None, date_to: Optional[str] = None) -> list[dict[str, Any]]:
    out = []
    for r in recs:
        if store and r["store_id"] != store or camera and r["camera_id"] != camera:
            continue
        if date_from and r["day"] < date_from or date_to and r["day"] > date_to:
            continue
        out.append(r)
    return out


# ---------------------------------------------------------------- standard CSV report
def report_rows(recs: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for r in sorted(recs, key=lambda x: (x["day"], x["analysis_id"], x["idx"])):
        base = {"store_id": r["store_id"], "camera_id": r["camera_id"], "timestamp": r["timestamp"]}
        if r["outcome"] == LITTER:
            rows += [{**base, "litter_class": c, "confidence_score": f"{s:.2f}", "detection_status": STATUS_OUT[LITTER]}
                     for c, s in r["objects"]]
        elif r["outcome"] == CLEAN:
            rows.append({**base, "litter_class": "", "confidence_score": "", "detection_status": STATUS_OUT[CLEAN]})
    return rows


def entries_report_rows(entries: Iterable[dict[str, Any]], store_id: str) -> list[dict[str, str]]:
    """Report rows of ONE analysis straight from its entries."""
    return report_rows([record("", {"storeKey": store_id}, e) for e in entries])


def to_csv(rows: Iterable[dict[str, str]]) -> str:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=REPORT_COLUMNS, lineterminator="\r\n")
    w.writeheader()
    for r in rows:
        w.writerow(safe_row({k: r.get(k, "") for k in REPORT_COLUMNS}))
    return buf.getvalue()


# ---------------------------------------------------------------- dashboard
def _week(day: str) -> str:
    try:
        d = dt.date.fromisoformat(day)
    except ValueError:
        return ""
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def dashboard(recs: list[dict[str, Any]], recent: int = 8) -> dict[str, Any]:
    """Statistics from validated final results only (rejected boxes never reach a record)."""
    analyses: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        analyses[r["analysis_id"]].append(r)

    def verdict(rs: list[dict[str, Any]]) -> str:
        if any(x["outcome"] == LITTER for x in rs):
            return LITTER
        return CLEAN if any(x["outcome"] == CLEAN for x in rs) else ERROR
    v = {a: verdict(rs) for a, rs in analyses.items()}
    judged = [r for r in recs if r["outcome"] != ERROR]
    litter_shots = [r for r in recs if r["outcome"] == LITTER]
    n_judged_analyses = sum(1 for x in v.values() if x != ERROR)
    classes = Counter(c for r in litter_shots for c, _ in r["objects"])

    def group(key: str) -> list[dict[str, Any]]:
        g: dict[str, dict[str, Any]] = {}
        for a, rs in analyses.items():
            k = rs[0][key] or "(none)"
            s = g.setdefault(k, {key: k, "analyses": 0, "litter_analyses": 0, "clean_analyses": 0,
                                 "error_analyses": 0, "litter_objects": 0})
            s["analyses"] += 1
            s[{LITTER: "litter_analyses", CLEAN: "clean_analyses", ERROR: "error_analyses"}[v[a]]] += 1
            s["litter_objects"] += sum(len(x["objects"]) for x in rs)
        return sorted(g.values(), key=lambda s: (-s["litter_analyses"], -s["analyses"], s[key]))

    def trend(keyf) -> list[dict[str, Any]]:
        t: dict[str, dict[str, Any]] = {}
        for a, rs in analyses.items():
            k = keyf(rs[0]["day"])
            if not k:
                continue
            s = t.setdefault(k, {"period": k, "analyses": 0, "litter_analyses": 0, "clean_analyses": 0,
                                 "litter_objects": 0})
            s["analyses"] += 1
            if v[a] == LITTER:
                s["litter_analyses"] += 1
            elif v[a] == CLEAN:
                s["clean_analyses"] += 1
            s["litter_objects"] += sum(len(x["objects"]) for x in rs)
        return sorted(t.values(), key=lambda s: s["period"])

    return {
        "total_analyses": len(analyses),
        "litter_analyses": sum(1 for x in v.values() if x == LITTER),
        "clean_analyses": sum(1 for x in v.values() if x == CLEAN),
        "error_analyses": sum(1 for x in v.values() if x == ERROR),
        "screenshots": {"total": len(recs), "litter": len(litter_shots),
                        "clean": sum(1 for r in recs if r["outcome"] == CLEAN),
                        "error": sum(1 for r in recs if r["outcome"] == ERROR)},
        "validated_litter_objects": sum(len(r["objects"]) for r in recs),
        "clean_percentage": round(100.0 * sum(1 for x in v.values() if x == CLEAN) / n_judged_analyses, 1)
        if n_judged_analyses else None,
        "litter_frequency": round(100.0 * len(litter_shots) / len(judged), 1) if judged else None,
        "class_distribution": [{"litter_class": c, "count": n} for c, n in classes.most_common()],
        "by_store": group("store_id"), "by_camera": group("camera_id"),
        "daily": trend(lambda d: d), "weekly": trend(_week),
        "recent_alerts": alerts(recs)[:recent],
    }


# ---------------------------------------------------------------- alerts
def alerts(recs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """One alert per screenshot with validated litter, newest first."""
    out = []
    for r in recs:
        if r["outcome"] != LITTER:
            continue
        out.append({"id": f"{r['analysis_id']}:{r['idx']}", "analysis_id": r["analysis_id"], "idx": r["idx"],
                    "store_id": r["store_id"], "camera_id": r["camera_id"], "timestamp": r["timestamp"],
                    "source_file": r["source_file"], "litter_count": len(r["objects"]),
                    "objects": [{"litter_class": c, "confidence_score": s} for c, s in r["objects"]],
                    "image_url": f"/api/sampled/jobs/{r['analysis_id']}/frames/{r['idx']}/annotated.jpg"})
    out.sort(key=lambda a: (a["timestamp"], a["analysis_id"], a["idx"]), reverse=True)
    return out
