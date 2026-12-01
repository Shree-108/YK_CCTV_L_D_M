"""One-off migration of the SQLite history into the S3 layout (owner decision 2026-12-01: latest analysis per video).

Reads storage/litter_monitor.db READ-ONLY (never modified or deleted) and the annotated screenshots on disk. For every
distinct video (by content SHA-256) the latest finished four-screenshot analysis is written through the same
``persist_video`` as a new analysis: 4 screenshots + individual CSV in its folder, entries merged into the complete CSV.
Entries come from the existing builder (daily_csv.job_entries), so they are exactly what the app exported.
Videos without a trustworthy recording time are skipped and listed (no time is invented).

    python -m backend.service.migrate                 # dry run: what would be written
    python -m backend.service.migrate --apply         # write (target = LDM_S3_BUCKET / LDM_S3_PREFIX)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def plan(db_path: Path) -> list[dict[str, Any]]:
    from backend.core.config import AppConfig
    from backend.services import daily_csv as dc
    from backend.services import garbage_export as ge
    cfg = AppConfig()
    query = ge.sqlite_query(db_path)                            # opens the file read-only (mode=ro)
    settings = ge.settings_from_config(cfg)
    classes = None
    meta = ROOT / "models/litter_yolo/v3_store_cctv/class_names.json"
    if meta.is_file():
        classes = set(json.loads(meta.read_text()))
    jobs = query("SELECT j.*, m.sha256, m.filename AS media_name, m.path AS media_path FROM sampled_jobs j "
                 "JOIN sampled_media m ON m.id = j.media_id WHERE j.state='done' ORDER BY j.finished_at, j.id", ())
    latest: dict[str, dict[str, Any]] = {}
    for j in jobs:
        latest[j["sha256"]] = j                                 # later analyses of the same content replace earlier
    out = []
    for sha, j in sorted(latest.items(), key=lambda kv: kv[1]["finished_at"] or ""):
        info, entries, no_time = dc.job_entries(query, settings, j["id"], classes)
        frames = query("SELECT idx, annotated_path FROM sampled_frames WHERE job_id=? ORDER BY idx", (j["id"],))
        shots = {f["idx"]: f["annotated_path"] for f in frames if f["annotated_path"] and Path(f["annotated_path"]).is_file()}
        finished = j["finished_at"] or j["created_at"]
        try:
            analysed_at = dc.iso(dt.datetime.fromisoformat(finished.replace("Z", "+00:00")))
        except (ValueError, AttributeError):
            analysed_at = dc.now_iso()
        store = "" if info["store_key"] == dc.UNASSIGNED else info["store_key"]
        out.append({"job_id": j["id"], "video": info["video"], "sha256": sha, "entries": entries, "no_time": no_time,
                    "screenshots": shots, "store_key": store, "cart_id": info["cart_id"] if store else "",
                    "store_name": info["store_name"] if store else "", "analysed_at": analysed_at,
                    "source": dc.source_file_info(info["video"], Path(j["media_path"]) if j["media_path"] else None)})
    return out


def run(apply: bool, db_path: Path) -> dict[str, Any]:
    from backend.service.documents import DocumentError, Target, client, persist_video, video_ref
    items = plan(db_path)
    t = Target.from_env()
    s3 = client(t) if apply else None
    report: dict[str, Any] = {"target": f"s3://{t.bucket}/{t.prefix}", "apply": apply, "videos": []}
    for it in items:
        ref = video_ref(it["video"], it["sha256"])
        row = {"job_id": it["job_id"], "video": it["video"], "ref": ref, "entries": len(it["entries"]),
               "screenshots": len(it["screenshots"])}
        if not it["entries"]:
            row["skipped"] = f"no trustworthy recording time ({it['no_time']} screenshot(s)); nothing invented"
        elif apply:
            try:
                res = persist_video(s3, t, ref=ref, store_key=it["store_key"], cart_id=it["cart_id"],
                                    store_name=it["store_name"], entries=it["entries"], source=it["source"],
                                    screenshots={i: Path(p).read_bytes() for i, p in it["screenshots"].items()},
                                    analysed_at=it["analysed_at"])
                row.update(folder=res["folder"], complete_total=res["complete"]["totalEntries"])
            except DocumentError as exc:
                row["error"] = str(exc)
        report["videos"].append(row)
    report["migrated_entries"] = sum(r["entries"] for r in report["videos"] if "skipped" not in r and "error" not in r)
    return report


if __name__ == "__main__":
    from backend.service.app import _load_env
    _load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--db", type=Path, default=ROOT / "storage" / "litter_monitor.db")
    a = ap.parse_args()
    print(json.dumps(run(a.apply, a.db), indent=1))
