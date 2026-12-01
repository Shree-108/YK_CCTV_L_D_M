"""Shadow / surface false-positive evaluation harness (offline, no side effects).

Runs the PRODUCTION still-image detection path on fixed CCTV frames - the same functions, in the same order, as
backend/services/pipeline.detect_image:

    roi_detect (automatic monitored region, as configured)  ->  apply_filters  ->  confirm_single_image

and stores every detection BEFORE the physical-object validation step, so the validation (backend/detection/
object_validation.py) can be evaluated on identical detector output (baseline = validation off).

No database writes, no alerts, no S3: the engine is loaded directly, the ROI service works on a temporary copy of
config/camera_roi.json. Output (git-ignored): storage/shadow_eval/<run>/

    python -m experiments.shadow_validation.harness dump  --manifest experiments/shadow_validation/manifest.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "storage" / "shadow_eval"


def components() -> tuple[Any, Any, Any]:
    """(engine, settings, roi service) exactly as the app builds them, without the app's side effects."""
    from backend.core.config import AppConfig
    from backend.core.settings import merged_settings
    from backend.detection.engine import YoloEngine
    from backend.services.roi_service import RoiService

    cfg = AppConfig()
    con = sqlite3.connect(f"file:{cfg.db_path}?mode=ro", uri=True)
    row = con.execute("SELECT value_json FROM settings WHERE key='global'").fetchone() if _has_col(con) else None
    glob = json.loads(row[0]) if row else {}
    version, path = con.execute("SELECT version, path FROM models WHERE active=1").fetchone()
    con.close()
    settings = merged_settings(glob)
    engine = YoloEngine(path, settings, version)
    tmp = Path(tempfile.mkdtemp(prefix="ldm_roi_"))
    store = tmp / "camera_roi.json"
    if Path(cfg.roi_store_path).is_file():
        shutil.copy(cfg.roi_store_path, store)
    roi = RoiService(store, tmp / "auto_roi", enabled=cfg.roi_mode == "on")
    return engine, settings, roi


def _has_col(con: sqlite3.Connection) -> bool:
    cols = [r[1] for r in con.execute("PRAGMA table_info(settings)")]
    return "value_json" in cols


def frames_for(item: dict[str, Any]) -> list[tuple[str, Any]]:
    """[(frame id, BGR image)] - stored app screenshots when given, else frames read at fractions of the video."""
    out: list[tuple[str, Any]] = []
    for p in item.get("screenshots", []):
        img = cv2.imread(p)
        if img is not None:
            out.append((Path(p).stem.split("_annotated")[0][-28:], img))
    fr = item.get("fractions") or []
    if fr:
        cap = cv2.VideoCapture(item["video"])
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for f in fr:
            idx = max(1, min(n - 1, int(round(f * n))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, img = cap.read()
            if ok:
                out.append((f"p{int(f * 100):02d}_f{idx:07d}", img))
        cap.release()
    return out


def dump(manifest: Path, run: str) -> Path:
    from backend.detection.filters import apply_filters, confirm_single_image
    from backend.services.roi_service import roi_detect

    engine, settings, roi = components()
    items = json.loads(manifest.read_text())
    out = OUT / run
    (out / "frames").mkdir(parents=True, exist_ok=True)
    records = []
    for item in items:
        ctx = roi.for_video("upload", item["video"], settings) if item.get("video") else None
        for fid, img in frames_for(item):
            key = f"{item['id']}__{fid}"
            fpath = out / "frames" / f"{key}.jpg"
            cv2.imwrite(str(fpath), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
            t0 = time.perf_counter()
            dets, info, block = roi_detect(engine, img, settings, ctx)
            apply_filters(dets, img.shape, settings)
            confirm_single_image(dets, settings)
            ms = (time.perf_counter() - t0) * 1000
            records.append({"key": key, "video_id": item["id"], "split": item["split"], "conditions": item["conditions"],
                            "frame": str(fpath), "shape": list(img.shape[:2]), "detect_ms": round(ms, 1),
                            "roi": None if block is None else {k: block.get(k) for k in ("status", "applied", "source")},
                            "dets": [{"bbox": [round(v, 1) for v in d.bbox], "cls": d.cls_name,
                                      "conf": round(d.confidence, 4), "status": d.status, "reason": d.reason}
                                     for d in dets]})
            print(f"{key}: {len(dets)} dets, {sum(d['status'] == 'confirmed' for d in records[-1]['dets'])} confirmed, "
                  f"{ms:.0f} ms", flush=True)
    (out / "baseline_dets.json").write_text(json.dumps(records, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dump"])
    ap.add_argument("--manifest", type=Path, default=Path(__file__).with_name("manifest.json"))
    ap.add_argument("--run", default="run1")
    a = ap.parse_args()
    print(dump(a.manifest, a.run))
