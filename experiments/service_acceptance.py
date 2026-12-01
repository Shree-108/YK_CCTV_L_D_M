"""Before/after acceptance: the EXISTING application vs the new database-free service, on the same real videos.

* app      the unchanged FastAPI app (create_app) in a sandbox: temporary storage + temporary SQLite, monitored
           region off (LDM_ROI=off), S3 upload off; the video goes through POST /api/sampled/media (auto_analyze)
           exactly like the UI, and the job's per-screenshot results and its daily-CSV entries are read back.
* service  backend.service.analysis.analyse_video on the same file (no database, temporary directory).

Each runs in its own process (peak memory = that process's peak working set). The parent compares per-screenshot
detections (class, confidence, box, status) and the 11-column entries field by field.

    python -m experiments.service_acceptance <video> <recording_date> [<video> <recording_date> ...]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _peak_mb() -> float:
    import psutil
    mi = psutil.Process().memory_info()
    return round(getattr(mi, "peak_wset", getattr(mi, "rss", 0)) / 2 ** 20, 1)


def run_app(video: str, recording: str) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="ldm_accept_app_"))
    os.environ.update({"LDM_ROI": "off", "LDM_S3_UPLOAD": "off", "LM_START_CAMERAS": "false",
                       "LDM_GARBAGE_EXPORT_DIR": str(tmp / "exports"), "LDM_GARBAGE_EXPORT_LEDGER": str(tmp / "l.db"),
                       "LDM_ROI_STORE": str(tmp / "roi.json")})
    from fastapi.testclient import TestClient

    from backend.core.config import AppConfig
    from backend.main import create_app
    cfg = AppConfig()
    cfg.storage_dir, cfg.db_path, cfg.start_cameras = tmp / "storage", tmp / "storage" / "acc.db", False
    cfg.ensure_dirs()
    t0 = time.perf_counter()
    with TestClient(create_app(cfg)) as c:
        with open(video, "rb") as f:
            r = c.post("/api/sampled/media", data={"auto_analyze": "true",
                                                   "recording_start": recording if "T" in recording else ""},
                       files={"file": (Path(video).name, f, "video/mp4")})
        r.raise_for_status()
        job_id = r.json()["job"]["id"] if "job" in r.json() else r.json()["job_id"]
        while True:
            j = c.get(f"/api/sampled/jobs/{job_id}").json()
            if j["state"] not in ("queued", "running"):
                break
            time.sleep(0.5)
        elapsed = time.perf_counter() - t0
        # the runner appends the daily CSV right AFTER marking the job done: keep the app alive until it is written
        deadline = time.time() + 120
        while time.time() < deadline and not list((cfg.storage_dir / "daily_csv").glob("*.csv")):
            time.sleep(0.5)
    import sqlite3
    con = sqlite3.connect(cfg.db_path)
    shots = {}
    for idx, outcome, rj in con.execute("SELECT idx, outcome, result_json FROM sampled_frames WHERE job_id=? "
                                        "ORDER BY idx", (job_id,)):
        res = json.loads(rj or "{}")
        shots[idx] = {"outcome": outcome, "detections": [[d["class"], d["confidence"], d["bbox"], d["status"]]
                                                         for d in res.get("detections", [])]}
    entries = []
    for p in sorted((cfg.storage_dir / "daily_csv").glob("*.csv")):
        from backend.services import daily_csv as dc
        for row in dc.read_rows(p):
            entries += row["entries"]
    return {"state": j["state"], "seconds": round(elapsed, 1), "peak_mb": _peak_mb(), "shots": shots,
            "entries": entries}


def run_service(video: str, recording: str) -> dict:
    from backend.core.settings import merged_settings
    from backend.detection.engine import YoloEngine
    from backend.service.analysis import analyse_video
    from backend.services import garbage_export as ge
    settings = merged_settings({})
    w = ROOT / "models/litter_yolo/v3_store_cctv/best.pt"
    t0 = time.perf_counter()
    engine = YoloEngine(w, settings, "v3_store_cctv")
    tmp = Path(tempfile.mkdtemp(prefix="ldm_accept_svc_"))
    es = ge.Settings(ROOT / "config/store_config.json", tmp, tmp, False)
    a = analyse_video(Path(video), Path(video).name, recording, engine=engine, settings=settings,
                      export_settings=es, workdir=tmp, allowed_classes=set(engine.class_names))
    elapsed = time.perf_counter() - t0
    import shutil
    shutil.rmtree(tmp)
    shots = {s["idx"]: {"outcome": s["outcome"], "detections": [[d["class"], d["confidence"], d["bbox"], d["status"]]
                                                                for d in s.get("detections", [])]}
             for s in a.screenshots}
    return {"seconds": round(elapsed, 1), "peak_mb": _peak_mb(), "shots": shots, "entries": a.entries,
            "timings_ms": a.timings_ms, "left_over": tmp.exists()}


def compare(video: str, recording: str) -> dict:
    out = {}
    for mode in ("app", "service"):
        p = subprocess.run([sys.executable, "-m", "experiments.service_acceptance", "--child", mode, video, recording],
                           cwd=ROOT, capture_output=True, text=True)
        line = [x for x in p.stdout.splitlines() if x.startswith("{")]
        if p.returncode or not line:
            raise RuntimeError(f"{mode} failed: {p.stderr[-2000:]}")
        out[mode] = json.loads(line[-1])
    a, s = out["app"], out["service"]
    shot_eq = {str(i): a["shots"].get(i) == s["shots"].get(i) for i in sorted(set(a["shots"]) | set(s["shots"]))}
    a_ent = [{k: v for k, v in e.items()} for e in a["entries"]]
    return {"video": Path(video).name, "recording": recording,
            "screenshots_identical": shot_eq, "entries_identical": a_ent == s["entries"],
            "n_entries": [len(a["entries"]), len(s["entries"])],
            "confirmed": [sum(d[3] == "confirmed" for sh in x["shots"].values() for d in sh["detections"])
                          for x in (a, s)],
            "seconds": {"app": a["seconds"], "service": s["seconds"]},
            "peak_mb": {"app": a["peak_mb"], "service": s["peak_mb"]},
            "service_timings_ms": s["timings_ms"], "service_tmp_left_over": s["left_over"],
            "app_state": a["state"]}


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        mode, video, rec = sys.argv[2:5]
        res = (run_app if mode == "app" else run_service)(video, rec)
        res["shots"] = {int(k): v for k, v in res["shots"].items()}
        print(json.dumps(res))
    else:
        args = sys.argv[1:]
        results = [compare(args[i], args[i + 1]) for i in range(0, len(args), 2)]
        outp = ROOT / "storage" / "service_acceptance.json"
        outp.write_text(json.dumps(results, indent=1))
        print(json.dumps(results, indent=1))
