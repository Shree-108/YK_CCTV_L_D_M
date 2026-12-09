"""The database-free backend (backend/service/app.py) end to end: real videos and images, the production model, a fake
S3, sqlite3 made unusable, no files left behind. Store: config/store_config.json (default_store cart_50)."""
from __future__ import annotations

import base64
import hashlib
import datetime as dt
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.service import documents as docs
from tests.conftest import FIXTURE_IMAGE, needs_v3
from tests.test_s3 import ClientError, FakeS3

PFX = "svc_test/"
SIX = "store_id,camera_id,timestamp,litter_class,confidence_score,detection_status"


def out_dir() -> str:
    d = docs.today()
    return f"{PFX}50/{d:%m-%Y}/{d:%d-%m-%Y}/litter-detection/"


@pytest.fixture
def svc(monkeypatch):
    from backend.service import app as appmod

    def no_db(*a, **k):
        raise AssertionError("the backend must not open a database")
    monkeypatch.setattr(sqlite3, "connect", no_db)
    monkeypatch.setattr(appmod, "_load_env", lambda: None)
    monkeypatch.setenv("LDM_S3_PREFIX", PFX)
    monkeypatch.setattr(appmod, "_service", None)
    fake = FakeS3()
    s = appmod.service()
    s._s3 = fake
    from fastapi.testclient import TestClient
    return TestClient(appmod.create_app()), fake, s


def _videos(make_video, n: int) -> list[Path]:
    img = cv2.imread(str(FIXTURE_IMAGE))
    out = []
    for k in range(n):                     # distinct content per video; NVR names whose span matches the 8 s length
        frames = [np.roll(img, 37 * (k + 1), axis=1), cv2.flip(img, 1), img, cv2.flip(img, 0)]
        start = 163013 + k * 100
        out.append(make_video(frames, repeat=10, fps=5.0,
                              name=f"20261119_20261119{start:06d}_20261119{start + 8:06d}_{start:06d}.mp4"))
    return out


def _upload(client, video: Path, recording: str = ""):
    with open(video, "rb") as f:
        return client.post("/api/sampled/media", data={"auto_analyze": "true", "recording_start": recording},
                           files={"file": (video.name, f, "video/mp4")})


def _upload_image(client, image: Path, capture: str = "2026-12-01T09:15:00", name: str | None = None):
    with open(image, "rb") as f:
        return client.post("/api/images", data={"capture_date": capture},
                           files={"file": (name or image.name, f, "image/jpeg")})


def _wait(client, job_id: str) -> dict:
    for _ in range(600):
        j = client.get(f"/api/sampled/jobs/{job_id}").json()
        if j["state"] not in ("queued", "running"):
            return j
        time.sleep(0.25)
    raise AssertionError("analysis did not finish")


def _complete_total(fake) -> int:
    """Entries of today's complete CSV (built on demand from the per-analysis CSVs)."""
    return docs.complete_text(fake, docs.Target("b", "r", PFX))[2]


def _own(fake, j) -> list[str]:
    """Every stored object of one analysis: ``<base>{analysis_id}_*`` + ``<base>{analysis_id}.csv``."""
    stem = f"{out_dir()}{j['analysis_id']}"
    return sorted(k for k in fake.objs if k.startswith(stem))


@needs_v3
def test_three_videos_each_folder_and_complete_accumulates(svc, make_video):
    client, fake, s = svc
    before_tmp = {p.name for p in Path(tempfile.gettempdir()).glob("ldm_job_*")}
    folders = []
    for i, v in enumerate(_videos(make_video, 3), start=1):
        r = _upload(client, v)
        assert r.status_code == 201, r.text
        j = _wait(client, r.json()["job_id"])
        assert j["state"] == "done" and j["lifecycle"] == "COMPLETED" and j["mode"] == "auto", j.get("error")
        assert j["kind"] == "video" and j["store_id"] == "cart_50" and j["store"]["cartId"] == "50"
        assert len(j["frames"]) == 8 and all(f["annotated_url"] for f in j["frames"])   # 8 s -> 8 moments
        folder = j["s3"]["folder"]
        assert folder == f"{out_dir()}{j['analysis_id']}_"                       # flat: no sub-folders
        assert _own(fake, j) == sorted([f"{folder}screenshot_0{n}.jpg" for n in range(1, 9)]
                                       + [f"{out_dir()}{j['analysis_id']}.csv"])
        assert j["s3"]["individual_csv"] == f"{out_dir()}{j['analysis_id']}.csv"
        assert all("/" not in k[len(out_dir()):] for k in fake.objs)
        snapshot = {k: fake.objs[k] for f in folders for k in fake.objs if k.startswith(f[:-1])}
        folders.append(folder)
        assert len(fake.objs) == 9 * i and _complete_total(fake) == 8 * i       # 8, 16, 24
        assert {k: fake.objs[k] for k in snapshot} == snapshot                    # earlier analyses unchanged
        assert all(f["annotated_url"].startswith(f"/api/sampled/jobs/{j['analysis_id']}/") for f in j["frames"])
        img = client.get(j["frames"][0]["annotated_url"])
        assert img.status_code == 200 and img.content[:2] == b"\xff\xd8"
        orig = client.get(j["frames"][0]["original_url"])                     # original preview (in memory)
        assert orig.status_code == 200 and orig.content[:2] == b"\xff\xd8"
    assert not [k for k in fake.objs if "cart_unassigned" in k]
    # UI views read from S3
    table = client.get(f"/api/detect/video/{j['id']}/report").json()
    assert table["columns"] == SIX.split(",") and table["total"] == sum(table["summary"].values())
    assert {r["detection_status"] for r in table["rows"]} <= {"LITTER_DETECTED", "NO_LITTER_DETECTED"}
    six = client.get(f"/api/detect/video/{j['id']}/report", params={"format": "csv"})
    assert six.text.splitlines()[0] == SIX
    doc = client.get(f"/api/detect/video/{j['id']}/report", params={"format": "document"})
    assert doc.headers["content-disposition"] == f'attachment; filename="{j["analysis_id"]}.csv"'
    assert '"cart_50",50,' in doc.text.replace("cart_50,50,", '"cart_50",50,')
    checks = client.get("/api/results/checks", params={"limit": 50}).json()
    assert checks["total"] == 24 and len(checks["rows"]) == 24 and checks["summary"]["total"] == 24
    assert {r["store_key"] for r in checks["rows"]} == {"cart_50"}
    assert {r["detection_status"] for r in checks["rows"]} <= {"LITTER_DETECTED", "NO_LITTER_DETECTED", "ERROR"}
    comp = client.get("/api/results/document.csv")
    lines = comp.text.splitlines()
    assert lines[0] == SIX and int(comp.headers["x-report-entries"]) == len(lines) - 1
    judged = sum(1 for r in checks["rows"] if r["detection_status"] != "ERROR")
    assert len(lines) - 1 >= judged                       # >= one row per analysed screenshot, none for errors
    assert client.get("/api/v1/reports/complete.csv").headers["x-report-entries"] == "24"   # 11-column document
    # duplicate submission: same analysis folder, nothing added, nothing rewritten
    n_objs = len(fake.objs)
    r = _upload(client, _videos(make_video, 1)[0])
    j = _wait(client, r.json()["job_id"])
    assert j["s3"]["folder"] == folders[0] and j["s3"]["individual_existed"]
    assert len(fake.objs) == n_objs and _complete_total(fake) == 24
    # health endpoints stay for deployment checks (not shown in the UI)
    sh = client.get("/api/system/health").json()
    comps = {c["component"]: c for c in sh["components"]}
    assert "database" not in comps and comps["storage"]["status"] == "operational" and "S3" in comps["storage"]["detail"]
    h = client.get("/api/health").json()
    assert h["database"] is None and h["persistence"]["kind"] == "s3" and h["cameras"]["configured"] == 0
    assert client.get("/api/v1/health").json()["default_store"] == {"storeKey": "cart_50", "cartId": 50}
    assert {p.name for p in Path(tempfile.gettempdir()).glob("ldm_job_*")} == before_tmp
    # after a restart the job is rebuilt from S3 - by its input id and by its analysis id
    s.jobs.clear()
    s.images.clear()
    for jid in (j["id"], j["analysis_id"]):
        j2 = client.get(f"/api/sampled/jobs/{jid}").json()
        assert j2["state"] == "done" and len(j2["frames"]) == 8 and j2["analysis_id"] == j["analysis_id"]
        assert client.get(j2["frames"][0]["annotated_url"]).status_code == 200
        assert j2["frames"][0]["original_url"] is None                      # originals are not stored in S3


@needs_v3
def test_image_video_image_accumulate_1_9_10(svc, make_video, tmp_path):
    """Owner acceptance: empty baseline, one image, one 8 s video (8 moments), another image -> complete CSV 1, 9, 10 entries."""
    client, fake, s = svc
    second = tmp_path / "second.png"
    cv2.imwrite(str(second), cv2.flip(cv2.imread(str(FIXTURE_IMAGE)), 1))
    totals = []
    for kind, path in (("image", FIXTURE_IMAGE), ("video", _videos(make_video, 1)[0]), ("image", second)):
        r = _upload_image(client, path) if kind == "image" else _upload(client, path)
        assert r.status_code == 201, r.text
        j = _wait(client, r.json()["job_id"])
        assert j["state"] == "done", j.get("error")
        totals.append(_complete_total(fake))
        ind = j["s3"]["individual_csv"]
        assert ind.startswith(out_dir()) and len(docs.parse(fake.objs[ind].decode(), ind)[0]["entries"]) == \
            (1 if kind == "image" else 8)
    assert totals == [1, 9, 10]                                    # the 8 s video gives 8 moments
    checks = client.get("/api/results/checks", params={"limit": 50}).json()
    assert checks["total"] == 10
    comp = client.get("/api/results/document.csv")
    assert comp.text.splitlines()[0] == SIX
    assert client.get("/api/v1/reports/complete.csv").headers["x-report-entries"] == "10"
    assert not [k for k in fake.objs if "cart_unassigned" in k]


@needs_v3
def test_image_analysis_outputs_roi_and_detections(svc):
    client, fake, s = svc
    r = _upload_image(client, FIXTURE_IMAGE, capture="2026-12-01")
    assert r.status_code == 201, r.text
    j = _wait(client, r.json()["job_id"])
    assert j["state"] == "done" and j["kind"] == "image" and j["lifecycle"] == "COMPLETED", j.get("error")
    assert j["summary"]["screenshots_planned"] == 1 and len(j["frames"]) == 1
    f = j["frames"][0]
    folder, ind = j["s3"]["folder"], j["s3"]["individual_csv"]
    assert _own(fake, j) == sorted([f"{folder}screenshot_01.jpg", ind]) and ind == f"{out_dir()}{j['analysis_id']}.csv"
    assert client.get(f["annotated_url"]).content == fake.objs[f"{folder}screenshot_01.jpg"]
    assert client.get(f["original_url"]).content == FIXTURE_IMAGE.read_bytes()     # the uploaded JPEG, unchanged
    (row,) = docs.parse(fake.objs[ind].decode(), "x")
    (e,) = row["entries"]
    assert row["storeKey"] == "cart_50" and row["cartId"] == 50 and row["storeName"] == ""
    assert e["capturedAt"] == "2026-12-01T00:00:00+05:30" and "time of day not given" in e["remark"]
    assert e["sourceFile"] == FIXTURE_IMAGE.name and e["imageName"].startswith(FIXTURE_IMAGE.stem + "_")
    assert all(d["status"] == "confirmed" for d in f["detections"])         # validated boxes only
    assert f["outcome"] in ("LITTER_DETECTED", "NO_LITTER_DETECTED", "ERROR")
    if e["detectionStatus"] == "litter_detected":
        assert e["litterClass"] and float(e["confidenceScore"]) > 0 and f["detections"]
        assert f["outcome"] == "LITTER_DETECTED" and f["litter_count"] == len(f["detections"])
    # the CSV download of this analysis is its individual CSV
    doc = client.get(f"/api/detect/video/{j['id']}/report", params={"format": "document"})
    assert doc.status_code == 200 and doc.content == fake.objs[ind]


@needs_v3
def test_image_uses_the_same_detection_pipeline(svc):
    """No separate inference path: the image job's boxes are exactly the shared detector + validation rules
    (analysis.analyse_pictures, also used for video screenshots) on the same pixels and pavement ROI."""
    from backend.service import roi as service_roi
    from backend.service.analysis import analyse_pictures
    client, fake, s = svc
    j = _wait(client, _upload_image(client, FIXTURE_IMAGE).json()["job_id"])
    from backend.service import enhance
    img, q = enhance.enhance(cv2.imread(str(FIXTURE_IMAGE)))             # the service improves a poor picture first
    vroi = service_roi.resolve({1: img}, "", s.settings, s.roi_store)
    res, _ = analyse_pictures(s.engine, {1: img}, s.settings, vroi, s.rules, {1: q.low})
    want = [(d.cls_name, round(float(d.confidence), 4), [round(float(v), 1) for v in d.bbox])
            for d in res[1].validated] if j["frames"][0]["outcome"] != "ERROR" else []
    got = [(d["class"], round(float(d["confidence"]), 4), [round(float(v), 1) for v in d["bbox"]])
           for d in j["frames"][0]["detections"]]
    assert got == want


@needs_v3
def test_reanalysis_with_changed_pictures_gets_a_new_folder(svc, make_video, monkeypatch):
    """The reported failure: re-running a video whose annotated screenshots changed raised 'already exists with
    different content'. Now the new analysis has its own folder; the earlier outputs stay intact; counted once."""
    from backend.service import analysis as an
    client, fake, s = svc
    video = _videos(make_video, 1)[0]
    j1 = _wait(client, _upload(client, video).json()["job_id"])
    before = dict(fake.objs)
    real = an.finish_picture

    def changed(*a, **k):                                # e.g. a newer drawing of the annotated screenshot
        check, shot, jpg = real(*a, **k)
        return check, shot, jpg + b"\x00"
    monkeypatch.setattr(an, "finish_picture", changed)
    j2 = _wait(client, _upload(client, video).json()["job_id"])
    assert j2["state"] == "done", j2.get("error")
    assert j2["s3"]["folder"] != j1["s3"]["folder"] and j2["analysis_id"] != j1["analysis_id"]
    assert {k: fake.objs[k] for k in before} == before
    assert _complete_total(fake) == 8
    assert client.get("/api/results/checks").json()["total"] == 8


@needs_v3
def test_bad_input_and_s3_failure_store_nothing(svc, make_video, tmp_path):
    client, fake, s = svc
    img = np.full((360, 640, 3), 120, np.uint8)
    v = make_video([img] * 4, repeat=10, name="clip.mp4")
    r = _upload(client, v, "2026-11-19")                                     # date only, file name has no time
    j = _wait(client, r.json()["job_id"])
    assert j["state"] == "failed" and "no recording time" in j["error"]
    # images: a supplied date must be valid, image types only, decodable content
    assert _upload_image(client, FIXTURE_IMAGE, capture="2026-13-45").status_code == 422
    assert _upload_image(client, FIXTURE_IMAGE, name="x.gif").status_code == 422
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"not an image")
    j = _wait(client, _upload_image(client, bad).json()["job_id"])
    assert j["state"] == "failed" and "could not be decoded" in j["error"]
    assert fake.objs == {}

    class Down(FakeS3):
        def put_object(self, **kw):
            raise ClientError("AccessDenied")
    s._s3 = Down()
    r = _upload(client, _videos(make_video, 1)[0])
    j = _wait(client, r.json()["job_id"])
    assert j["state"] == "failed" and "not stored in S3" in j["error"] and j["lifecycle"] == "FAILED"


@needs_v3
def test_upload_without_date_or_store_uses_analysis_date_and_default_store(svc, make_video):
    """The upload UI sends only the file: store = default_store cart_50, S3 day folder = the analysis date assigned at
    upload (IST); with no verified recording time capturedAt = that date 00:00:00, and the remark says it is NOT a
    recording timestamp. A verified recording time (NVR file name) is still used as capturedAt."""
    client, fake, s = svc
    today = docs.today()
    img = cv2.imread(str(FIXTURE_IMAGE))
    r = _upload(client, make_video([img, cv2.flip(img, 1)] * 2, repeat=10, name="clip.mp4"))      # no date anywhere
    assert r.status_code == 201 and r.json()["analysis_date"] == today.isoformat()
    j = _wait(client, r.json()["job_id"])
    assert j["state"] == "done", j["error"]
    assert j["analysis_date"] == today.isoformat() and j["store_id"] == "cart_50"
    assert j["s3"]["folder"].startswith(out_dir())
    assert all(f["recording_timestamp"] is None for f in j["frames"])        # no recording time is shown
    entries = s.jobs[j["id"]]["entries"]
    assert {e["capturedAt"] for e in entries} == {f"{today.isoformat()}T00:00:00+05:30"}
    assert all("NOT a recording timestamp" in e["remark"] for e in entries)
    assert _complete_total(fake) == 8

    ri = client.post("/api/images", files={"file": (FIXTURE_IMAGE.name, FIXTURE_IMAGE.read_bytes(), "image/jpeg")})
    assert ri.status_code == 201
    ji = _wait(client, ri.json()["job_id"])
    assert ji["state"] == "done" and ji["s3"]["folder"].startswith(out_dir())
    (e,) = s.jobs[ji["id"]]["entries"]
    assert e["capturedAt"] == f"{today.isoformat()}T00:00:00+05:30" and "NOT a recording timestamp" in e["remark"]
    assert _complete_total(fake) == 9                                        # the complete CSV keeps accumulating

    nvr = _videos(make_video, 1)[0]                                          # verified recording time in the name
    jn = _wait(client, _upload(client, nvr).json()["job_id"])
    assert jn["state"] == "done" and jn["s3"]["folder"].startswith(out_dir())
    assert all(e["capturedAt"].startswith("2026-11-19T16:30") for e in s.jobs[jn["id"]]["entries"])
    assert not any("NOT a recording timestamp" in e["remark"] for e in s.jobs[jn["id"]]["entries"])
    assert _complete_total(fake) == 17


def test_analysis_date_is_assigned_at_upload_and_used_for_the_s3_folder(svc, monkeypatch):
    """Midnight: the job keeps the date it was uploaded on, and persist_analysis files it under that day."""
    from backend.service import app as appmod
    client, fake, s = svc
    monkeypatch.setattr(docs, "today", lambda: dt.date(2026, 12, 2))
    tmp = Path(tempfile.mkdtemp())
    (tmp / "a.jpg").write_bytes(b"x")
    s.q = type("Q", (), {"put": lambda self, ref: None})()                  # do not run the worker
    job = s.submit(tmp / "a.jpg", tmp, "a.jpg", "0" * 64, "", None, None, "image")
    assert job["analysis_date"] == "2026-12-02"
    assert appmod.public_job(s.jobs[job["id"]])["analysis_date"] == "2026-12-02"
    s.jobs.pop(job["id"])
    shutil.rmtree(tmp, ignore_errors=True)


@needs_v3
def test_cron_analyze_picks_image_or_video_and_stores_img_and_csv(svc, make_video):
    """POST /api/v1/analyze (the cron endpoint): one field ``file``; the extension selects the image analysis or the
    video analysis; it answers only after the pictures and the CSV are directly in S3 under litter-detection/."""
    client, fake, s = svc
    with open(FIXTURE_IMAGE, "rb") as f:
        r = client.post("/api/v1/analyze", data={"recording_date": "2026-12-01T09:15:00"},
                        files={"file": (FIXTURE_IMAGE.name, f, "image/jpeg")})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["status"] == "success" and b["kind"] == "image" and len(b["screenshots"]) == 1
    assert b["message"].startswith("Image ") and f"s3://{s.target.bucket}/{out_dir()}" in b["message"]
    assert b["s3"]["folder"] == out_dir() and b["s3"]["csv"].startswith(out_dir()) and b["s3"]["csv"].endswith(".csv")
    assert all(k in fake.objs and "/" not in k[len(out_dir()):] for k in b["s3"]["screenshots"] + [b["s3"]["csv"]])
    assert not [k for k in fake.objs if k.endswith("_complete.csv")]

    video = _videos(make_video, 1)[0]
    with open(video, "rb") as f:                                   # no date: taken from the NVR file name
        r = client.post("/api/v1/analyze", files={"file": (video.name, f, "video/mp4")})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["status"] == "success" and b["kind"] == "video" and len(b["screenshots"]) == 8
    stem = b["s3"]["csv"][:-len(".csv")]
    assert len(b["s3"]["screenshots"]) == 8 and all(k.startswith(stem + "_screenshot_") for k in b["s3"]["screenshots"])
    assert _complete_total(fake) == 9
    # the job is readable again from S3 after a restart
    s.jobs.clear()
    s.images.clear()
    j = client.get(f"/api/sampled/jobs/{b['job_id']}").json()
    assert j["state"] == "done" and j["s3"]["folder"] == stem + "_" and j["s3"]["individual_csv"] == b["s3"]["csv"]
    assert client.get(j["frames"][0]["annotated_url"]).content == fake.objs[b["s3"]["screenshots"][0]]

    n = len(fake.objs)
    assert client.post("/api/v1/analyze", files={"file": ("notes.txt", b"x", "text/plain")}).status_code == 422
    assert client.post("/api/v1/analyze", data={"recording_date": "yesterday"},
                       files={"file": ("a.jpg", FIXTURE_IMAGE.read_bytes(), "image/jpeg")}).status_code == 422
    assert client.post("/api/v1/analyze").status_code == 422
    assert len(fake.objs) == n                                     # refused requests store nothing


@needs_v3
def test_cron_analyze_from_s3_path_uses_its_cart_and_day(svc):
    """The cron sends only the S3 path of a cart photo: training_bot/<cart>/<MM-YYYY>/<DD-MM-YYYY>/<file>. The cart
    (also one not in store_config.json) and the day come from the path; results land in <cart>/<MM-YYYY>/<DD-MM-YYYY>/
    litter-detection/ of the output prefix (pictures and CSV directly, no sub-folders)."""
    client, fake, s = svc
    src = "training_bot/54/12-2026/08-12-2026/counter_a0ff3a60fd5b02de.jpg"
    fake.put_object(Bucket="x", Key=src, Body=FIXTURE_IMAGE.read_bytes(), ContentType="image/jpeg",
                    ChecksumSHA256=base64.b64encode(hashlib.sha256(FIXTURE_IMAGE.read_bytes()).digest()).decode())
    uri = f"s3://{s.target.bucket}/{src}"
    r = client.post("/api/v1/analyze", json={"s3_uri": uri})
    assert r.status_code == 200, r.text
    b = r.json()
    base = f"{PFX}54/12-2026/08-12-2026/litter-detection/"
    assert b["status"] == "success" and b["kind"] == "image" and b["source"] == uri
    assert b["analysis_date"] == "2026-12-08" and b["store"]["storeKey"] == "cart_54" and b["store"]["cartId"] == "54"
    assert b["store"]["storeName"] == ""                                      # never invented
    assert b["s3"]["folder"] == base and b["s3"]["csv"].startswith(f"{base}counter_a0ff3a60fd5b02de_")
    assert sorted(k for k in fake.objs if k.startswith(base)) == sorted(b["s3"]["screenshots"] + [b["s3"]["csv"]])
    assert b["entries"][0]["capturedAt"].startswith("2026-12-08T")           # the day of the source folder
    assert b["entries"][0]["sourceFile"] == "counter_a0ff3a60fd5b02de.jpg"
    assert fake.objs[b["s3"]["screenshots"][0]][:2] == b"\xff\xd8"
    assert fake.objs[src] == FIXTURE_IMAGE.read_bytes()                       # the source is never changed
    assert not [k for k in fake.objs if k.startswith(f"{PFX}50/")]          # not filed under the default cart
    # a repeated cron call is idempotent: same folder, nothing added
    r2 = client.post("/api/v1/analyze", data={"s3_uri": uri})               # form fields work as well as JSON
    assert r2.status_code == 200 and r2.json()["s3"]["csv"] == b["s3"]["csv"] and r2.json()["s3"]["already_stored"]
    assert sorted(k for k in fake.objs if k.startswith(base)) == sorted(b["s3"]["screenshots"] + [b["s3"]["csv"]])

    n = len(fake.objs)
    bad = [({"s3_uri": "s3://someone-elses-bucket/" + src}, 403),
           ({"s3_uri": uri.replace("counter_", "missing_")}, 404),
           ({"s3_uri": uri, "store_id": "cart_50"}, 422),                    # contradicts the cart folder
           ({"s3_uri": uri.replace(".jpg", ".txt")}, 422),
           ({"s3_uri": f"s3://{s.target.bucket}/{b['s3']['screenshots'][0]}"}, 422),   # a result, not a source
           ({}, 422)]
    for body, code in bad:
        assert client.post("/api/v1/analyze", json=body).status_code == code, body
    assert len(fake.objs) == n                                               # refused requests store nothing


def test_main_backend_serves_the_s3_api(svc, cfg, monkeypatch):
    """backend/main.py mounts /api/v1 of the S3 service (one backend, one port): an s3_uri is analysed into S3 exactly
    as by the service, without links to the service's own screenshot routes (the main app has none for them)."""
    import _sqlite3
    from fastapi.testclient import TestClient
    from backend.main import create_app
    _, fake, s = svc
    monkeypatch.setattr(sqlite3, "connect", _sqlite3.connect)      # the main app keeps its own database
    src = "training_bot/54/12-2026/08-12-2026/counter_main_app.jpg"
    body = FIXTURE_IMAGE.read_bytes()
    fake.put_object(Bucket="x", Key=src, Body=body, ContentType="image/jpeg",
                    ChecksumSHA256=base64.b64encode(hashlib.sha256(body).digest()).decode())
    cfg.s3_api = True
    with TestClient(create_app(cfg)) as c:
        assert c.get("/api/v1/health").json()["s3"]["prefix"] == PFX
        r = c.post("/api/v1/analyze", json={"s3_uri": f"s3://{s.target.bucket}/{src}"})
        assert r.status_code == 200, r.text
        b = r.json()
        assert b["status"] == "success" and b["store"]["storeKey"] == "cart_54"
        assert fake.objs[b["s3"]["screenshots"][0]][:2] == b"\xff\xd8"
        assert all(f["annotated_url"] is None and f["original_url"] is None for f in b["screenshots"])
        assert c.post("/api/v1/analyze", json={"s3_uri": "s3://someone-elses-bucket/" + src}).status_code == 403
    cfg.s3_api = False
    assert not [p for p in create_app(cfg).openapi()["paths"] if p.startswith("/api/v1/")]


def test_captured_date_is_checked_before_the_upload(svc):
    """The Analysis page's "Captured date": a bad or future date is refused before anything is kept."""
    client, fake, s = svc
    future = (docs.today() + __import__("datetime").timedelta(days=1)).isoformat()
    for bad in ("2026-13-45", "08-12-2026", future):
        r = client.post("/api/images", data={"captured_date": bad},
                        files={"file": (FIXTURE_IMAGE.name, FIXTURE_IMAGE.read_bytes(), "image/jpeg")})
        assert r.status_code == 422, (bad, r.text)
    assert fake.objs == {} and not s.jobs
