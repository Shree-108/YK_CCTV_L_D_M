"""The database-free backend (backend/service/app.py) end to end: real videos and images, the production model, a fake
S3, sqlite3 made unusable, no files left behind. Store: config/store_config.json (default_store cart_50)."""
from __future__ import annotations

import datetime as dt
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


def out_dir() -> str:
    d = docs.today()
    return f"{PFX}{d:%m-%Y}/{d:%d-%m-%Y}/cart_50/output_data/"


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
    key = docs.complete_key(docs.Target("b", "r", PFX), "cart_50", docs.today())
    return sum(len(r["entries"]) for r in docs.parse(fake.objs[key].decode(), key))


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
        assert len(j["frames"]) == 4 and all(f["annotated_url"] for f in j["frames"])
        folder = j["s3"]["folder"]
        assert folder == f"{out_dir()}{j['analysis_id']}/"
        keys = sorted(k for k in fake.objs if k.startswith(folder))
        assert keys == sorted([f"{folder}screenshot_0{n}.jpg" for n in range(1, 5)]
                              + [f"{folder}original_0{n}.jpg" for n in range(1, 5)] + [f"{folder}2026_11_19.csv"])
        snapshot = {k: fake.objs[k] for f in folders for k in fake.objs if k.startswith(f)}
        folders.append(folder)
        assert j["s3"]["complete"]["totalEntries"] == 4 * i                       # 4, 8, 12
        assert j["s3"]["complete"]["key"] == f"{out_dir()}{docs.today():%Y_%m_%d}_complete.csv"
        assert {k: fake.objs[k] for k in snapshot} == snapshot                    # earlier folders unchanged
        assert all(f["annotated_url"].startswith(f"/api/sampled/jobs/{j['analysis_id']}/") for f in j["frames"])
        img = client.get(j["frames"][0]["annotated_url"])
        assert img.status_code == 200 and img.content[:2] == b"\xff\xd8"
        orig = client.get(j["frames"][0]["original_url"])                     # restored original preview
        assert orig.status_code == 200 and orig.content == fake.objs[f"{folder}original_01.jpg"]
    assert not [k for k in fake.objs if "cart_unassigned" in k]
    # UI views read from S3
    table = client.get(f"/api/detect/video/{j['id']}/report").json()
    assert table["total"] == 4 and sum(table["summary"].values()) == 4
    doc = client.get(f"/api/detect/video/{j['id']}/report", params={"format": "document"})
    assert doc.headers["content-disposition"] == 'attachment; filename="2026_11_19.csv"'
    assert '"cart_50",50,' in doc.text.replace("cart_50,50,", '"cart_50",50,')
    checks = client.get("/api/results/checks", params={"limit": 50}).json()
    assert checks["total"] == 12 and len(checks["rows"]) == 12 and checks["summary"]["total"] == 12
    assert {r["store_key"] for r in checks["rows"]} == {"cart_50"} and {r["cart_id"] for r in checks["rows"]} == {"50"}
    comp = client.get("/api/results/document.csv")
    assert comp.headers["x-report-entries"] == "12" and comp.headers["content-disposition"].endswith('_complete.csv"')
    # duplicate submission: same analysis folder, nothing added, nothing rewritten
    n_objs = len(fake.objs)
    r = _upload(client, _videos(make_video, 1)[0])
    j = _wait(client, r.json()["job_id"])
    assert j["s3"]["folder"] == folders[0]
    assert j["s3"]["complete"]["written"] is False and j["s3"]["complete"]["totalEntries"] == 12
    assert len(fake.objs) == n_objs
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
        assert j2["state"] == "done" and len(j2["frames"]) == 4 and j2["analysis_id"] == j["analysis_id"]
        assert client.get(j2["frames"][0]["annotated_url"]).status_code == 200
        assert client.get(j2["frames"][0]["original_url"]).status_code == 200  # original served from S3


@needs_v3
def test_image_video_image_accumulate_1_5_6(svc, make_video, tmp_path):
    """Owner acceptance: empty baseline, one image, one video, another image -> complete CSV 1, 5, 6 entries."""
    client, fake, s = svc
    second = tmp_path / "second.png"
    cv2.imwrite(str(second), cv2.flip(cv2.imread(str(FIXTURE_IMAGE)), 1))
    totals = []
    for kind, path in (("image", FIXTURE_IMAGE), ("video", _videos(make_video, 1)[0]), ("image", second)):
        r = _upload_image(client, path) if kind == "image" else _upload(client, path)
        assert r.status_code == 201, r.text
        j = _wait(client, r.json()["job_id"])
        assert j["state"] == "done", j.get("error")
        totals.append(j["s3"]["complete"]["totalEntries"])
        assert _complete_total(fake) == totals[-1]
        ind = j["s3"]["individual_csv"]
        assert ind.startswith(out_dir()) and len(docs.parse(fake.objs[ind].decode(), ind)[0]["entries"]) == \
            (1 if kind == "image" else 4)
    assert totals == [1, 5, 6]
    checks = client.get("/api/results/checks", params={"limit": 50}).json()
    assert checks["total"] == 6
    comp = client.get("/api/results/document.csv")
    assert comp.headers["x-report-entries"] == "6"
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
    folder = j["s3"]["folder"]
    assert folder.startswith(out_dir())
    assert sorted(k for k in fake.objs if k.startswith(folder)) == sorted(
        [f"{folder}screenshot_01.jpg", f"{folder}original_01.jpg", f"{folder}2026_12_01.csv"])
    assert fake.objs[f"{folder}original_01.jpg"] == FIXTURE_IMAGE.read_bytes()     # the uploaded JPEG, unchanged
    assert client.get(f["annotated_url"]).content == fake.objs[f"{folder}screenshot_01.jpg"]
    assert client.get(f["original_url"]).content == FIXTURE_IMAGE.read_bytes()
    (row,) = docs.parse(fake.objs[f"{folder}2026_12_01.csv"].decode(), "x")
    (e,) = row["entries"]
    assert row["storeKey"] == "cart_50" and row["cartId"] == 50 and row["storeName"] == ""
    assert e["capturedAt"] == "2026-12-01T00:00:00+05:30" and "time of day not given" in e["remark"]
    assert e["sourceFile"] == FIXTURE_IMAGE.name and e["imageName"].startswith(FIXTURE_IMAGE.stem + "_")
    confirmed = [d for d in f["detections"] if d["status"] == "confirmed"]
    if e["detectionStatus"] == "litter_detected":
        assert e["litterClass"] and float(e["confidenceScore"]) > 0 and confirmed
    # the CSV download of this analysis is its individual CSV
    doc = client.get(f"/api/detect/video/{j['id']}/report", params={"format": "document"})
    assert doc.status_code == 200 and doc.headers["content-disposition"] == 'attachment; filename="2026_12_01.csv"'


@needs_v3
def test_image_uses_the_same_detection_pipeline(svc):
    """No separate inference path: the image job's detections are exactly pipeline.detect_image on the same pixels
    with the same service settings and pavement ROI."""
    from backend.service import roi as service_roi
    from backend.services.pipeline import detect_image
    client, fake, s = svc
    j = _wait(client, _upload_image(client, FIXTURE_IMAGE).json()["job_id"])
    img = cv2.imread(str(FIXTURE_IMAGE))
    vroi = service_roi.resolve({1: img}, "", s.settings, s.roi_store)
    ref = detect_image(s.engine, img, s.settings, None, None, None, "upload", FIXTURE_IMAGE.name, None,
                       source_type="image", roi=vroi.ctx)
    want = [(d["class"], round(float(d["confidence"]), 6), [round(float(v), 2) for v in d["bbox"]], d["status"])
            for d in ref["detections"]]
    got = [(d["class"], round(float(d["confidence"]), 6), [round(float(v), 2) for v in d["bbox"]], d["status"])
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
    real = an.detect_picture

    def changed(*a, **k):                                # e.g. a newer drawing of the annotated screenshot
        check, shot, jpg, ms = real(*a, **k)
        return check, shot, jpg + b"\x00", ms
    monkeypatch.setattr(an, "detect_picture", changed)
    j2 = _wait(client, _upload(client, video).json()["job_id"])
    assert j2["state"] == "done", j2.get("error")
    assert j2["s3"]["folder"] != j1["s3"]["folder"] and j2["analysis_id"] != j1["analysis_id"]
    assert {k: fake.objs[k] for k in before if not k.endswith("_complete.csv")} == \
        {k: v for k, v in before.items() if not k.endswith("_complete.csv")}
    assert j2["s3"]["complete"]["totalEntries"] == 4 and _complete_total(fake) == 4
    assert client.get("/api/results/checks").json()["total"] == 4


@needs_v3
def test_bad_input_and_s3_failure_store_nothing(svc, make_video, tmp_path):
    client, fake, s = svc
    img = np.full((360, 640, 3), 120, np.uint8)
    v = make_video([img] * 4, repeat=10, name="clip.mp4")
    r = _upload(client, v)                                                   # no date anywhere
    assert r.status_code == 422 and "recording date" in r.text
    r = _upload(client, v, "2026-11-19")                                     # date only, file name has no time
    j = _wait(client, r.json()["job_id"])
    assert j["state"] == "failed" and "no recording time" in j["error"]
    # images: date required and valid, image types only, decodable content
    assert _upload_image(client, FIXTURE_IMAGE, capture="").status_code == 422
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
