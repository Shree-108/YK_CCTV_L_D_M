"""Monitored pavement ROI in the S3 analysis service (backend/service/roi.py, owner brief 2026-12-01).

Synthetic street video (top 35 %: coloured shop, bottom: grey pavement) + the fake segmenter / engine of
tests/test_roi_service.py, so no segmentation weights are needed.
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.core.settings import merged_settings
from backend.detection.types import CONFIRMED, REJECTED, Detection
from backend.service import roi as service_roi
from backend.service.analysis import analyse_video
from backend.service.validation import Rules
from backend.services import garbage_export as ge
from backend.services import roi_service as rs
from tests.conftest import needs_v3
from tests.test_roi_service import FakeEngine, FakeSeg, street

ROOT = Path(__file__).resolve().parents[1]
NAME = "20261119_20261119163013_20261119163021_163013.mp4"
TOP = int(0.35 * 360)                                  # first pavement row of street()
NO_PEOPLE = Rules(people_check=False)                  # no COCO person model in these unit tests


@pytest.fixture(autouse=True)
def roi_on(monkeypatch):
    monkeypatch.setenv("LDM_ROI", "on")                # tests/conftest.py switches it off globally
    seg = FakeSeg()
    rs.set_segmenter(seg)
    yield seg
    rs.set_segmenter(None)


def textured(img: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    """Sensor-noise texture (same on every channel, so grey stays grey) that survives video encoding: the shared
    street() fixture's faint noise is erased by mp4v and the picture would rightly count as 'no image detail'
    (backend/sampling/frame_quality.integrity_problem). Real CCTV pictures always carry this texture."""
    n = np.random.default_rng(3).normal(0, sigma, img.shape[:2])[..., None]
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def svc_settings():
    return merged_settings({"roi": service_roi.SERVICE_ROI}, {"roi": {"exclude_people": False}})


def run(make_video, tmp_path, boxes, frame=None):
    img = textured(street()) if frame is None else frame
    video = make_video([img, img, img, img], repeat=10, fps=5.0, name=NAME)
    eng = FakeEngine(boxes)
    exp = ge.Settings(ROOT / "config/store_config.json", Path(tempfile.gettempdir()), Path(tempfile.gettempdir()),
                      False)
    a = analyse_video(video, NAME, "2026-11-19", engine=eng, settings=svc_settings(), export_settings=exp,
                      workdir=tmp_path / "work", rules=NO_PEOPLE)
    return a, eng


# ---------------------------------------------------------------- object-level spatial validation
def test_on_pavement_keeps_boundary_litter_and_drops_off_region_objects():
    r = svc_settings().roi
    mask = np.zeros((360, 640), bool)
    mask[TOP:] = True
    boxes = [[100, 250, 150, 300],          # fully on the pavement
             [100, 30, 150, 80],            # on the shop shelves: contact point and box outside
             [300, TOP - 20, 350, TOP + 30],  # crosses the edge, contact point inside: kept
             [400, TOP - 45, 450, TOP + 2],   # contact point just inside the tolerance, little overlap: dropped
             [500, TOP - 60, 560, TOP - 3]]   # contact point within tolerance but < min_contact_overlap: dropped
    assert rs.on_pavement(boxes, mask, r) == [True, False, True, False, False]


def test_exclude_outside_roi_rejects_and_lists_them():
    r = svc_settings().roi
    img = street()
    ctx = rs.RoiContext("cam", {"polygons": [{"points": [[0, 0.35], [1, 0.35], [1, 1], [0, 1]], "holes": []}]},
                        "auto")
    block = {"mode": "filter"}
    dets = [Detection([100, 30, 150, 80], 0, "plastic_bag", 0.9), Detection([100, 250, 150, 300], 0, "paper", 0.9)]
    for d in dets:
        d.status = CONFIRMED
    assert rs.exclude_outside_roi(dets, ctx, img.shape, r, block) == 1
    assert dets[0].status == REJECTED and dets[0].reason == rs.OUTSIDE_ROI and dets[1].status == CONFIRMED
    assert block["excluded_outside"][0]["class"] == "plastic_bag" and block["dropped_outside"] == 1


def test_seeded_growth_needs_outdoor_ground():
    seed = np.zeros((100, 100), bool)
    seed[60:, :50] = True                          # outdoor ground on the left
    ext = seed.copy()
    ext[60:, 50:] = True                           # "floor" next to it (night paving): joins
    ext[:30, :] = True                             # a separate floor area with no outdoor ground (shop): never joins
    region, grown = rs.grow_from_seeds(seed, ext, 0.10)
    assert region[80, 90] and not region[10, 10] and 0.4 < grown < 0.6
    near, _ = rs.grow_from_seeds(seed, ext, 0.10, max_dist_px=10)       # distance-limited: only next to the seeds
    assert near[80, 55] and not near[80, 90]


# ---------------------------------------------------------------- per-screenshot decisions
def test_litter_off_the_pavement_is_excluded_not_counted(make_video, tmp_path):
    a, eng = run(make_video, tmp_path, [(100, 30, 150, 80, 0.9)])        # only on the shop shelves
    assert eng.seen and all(s.shape == (360, 640, 3) for s in eng.seen)   # unchanged full frame to the detector
    assert [e["detectionStatus"] for e in a.entries] == ["clean"] * 8          # 8 s video: 8 moments
    assert not any("outside" in e["remark"] for e in a.entries)          # rejected boxes are not reported
    assert all(e["litterClass"] == "" for e in a.entries)
    assert a.roi["applied"] and a.roi["reliable"] and a.roi["polygons"]
    shot = a.screenshots[0]
    assert shot["outcome"] == "NO_LITTER_DETECTED" and shot["roi"]["dropped_outside"] == 1
    assert shot["detections"] == [] and shot["rejected"] == {"outside_roi": 1}    # never shown / counted
    assert set(a.originals) == set(range(1, 9)) and all(b[:2] == b"\xff\xd8" for b in a.originals.values())


def test_litter_on_and_across_the_pavement_edge_is_detected(make_video, tmp_path):
    a, _ = run(make_video, tmp_path, [(100, 250, 150, 300, 0.9), (300, TOP - 20, 350, TOP + 30, 0.8)])
    assert [e["detectionStatus"] for e in a.entries] == ["litter_detected"] * 8
    assert all(e["remark"].startswith("2 litter objects") for e in a.entries)


def test_same_roi_on_every_moment_voted_over_at_most_four(make_video, tmp_path):
    a, _ = run(make_video, tmp_path, [])
    polys = [json.dumps(s["roi"]["polygons"]) for s in a.screenshots]
    assert len(set(polys)) == 1 and a.roi["frames_used"] == 4


def test_no_pavement_checks_the_bottom_60_percent_never_an_error(make_video, tmp_path):
    """Owner brief 2026-12-08: the pavement check never blocks detection (night CCTV was 'NOT ANALYSED')."""
    rng = np.random.default_rng(1)                 # textured shop interior, no pavement anywhere
    shop = np.clip(np.array((40, 80, 160), np.float32) + rng.normal(0, 8, (360, 640, 3)), 0, 255).astype(np.uint8)
    a, eng = run(make_video, tmp_path, [(100, 30, 150, 80, 0.9), (300, 250, 350, 300, 0.9)], frame=shop)
    assert eng.seen                                                        # the detector always runs
    assert [e["detectionStatus"] for e in a.entries] == ["litter_detected"] * 8   # the top box is above the region
    assert all("bottom 60 %" in e["remark"] for e in a.entries)
    assert not any(s["outcome"] == "ERROR" for s in a.screenshots)
    assert a.roi["applied"] and a.roi["source"] == "fallback" and a.roi["polygons"][0]["points"][0] == [0.0, 0.4]


def run_image(tmp_path, boxes, frame=None, capture="2026-12-01T09:00:00"):
    from backend.service.analysis import analyse_image
    p = tmp_path / "street.jpg"
    cv2.imwrite(str(p), street() if frame is None else frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    eng = FakeEngine(boxes)
    exp = ge.Settings(ROOT / "config/store_config.json", Path(tempfile.gettempdir()), Path(tempfile.gettempdir()),
                      False)
    return analyse_image(p, "street.jpg", capture, engine=eng, settings=svc_settings(), export_settings=exp,
                         rules=NO_PEOPLE), eng


def test_image_gets_the_same_pavement_roi_and_validation(tmp_path):
    """Image Analysis: same ROI resolution, full frame to the detector, off-pavement boxes excluded, same rules."""
    a, eng = run_image(tmp_path, [(100, 30, 150, 80, 0.9), (100, 250, 150, 300, 0.9)])
    assert a.kind == "image" and len(a.entries) == 1 and eng.seen and eng.seen[0].shape == (360, 640, 3)
    (e,) = a.entries
    assert e["detectionStatus"] == "litter_detected" and e["remark"].startswith("1 litter object")
    assert "outside" not in e["remark"]
    assert a.roi["applied"] and a.roi["reliable"] and a.roi["polygons"] and a.roi["frames_used"] == 1
    shot = a.screenshots[0]
    assert shot["outcome"] == "LITTER_DETECTED" and shot["roi"]["dropped_outside"] == 1
    assert [d["status"] for d in shot["detections"]] == ["confirmed"] and shot["rejected"] == {"outside_roi": 1}
    assert set(a.images) == {1} and set(a.originals) == {1}
    assert a.store_key == "cart_50" and a.cart_id == "50" and a.store_source == "default"


def test_image_without_pavement_is_still_checked(tmp_path):
    rng = np.random.default_rng(1)
    shop = np.clip(np.array((40, 80, 160), np.float32) + rng.normal(0, 8, (360, 640, 3)), 0, 255).astype(np.uint8)
    a, eng = run_image(tmp_path, [(100, 30, 150, 80, 0.9)], frame=shop)
    assert eng.seen and a.entries[0]["detectionStatus"] == "clean"        # the only box is above the bottom 60 %
    assert "bottom 60 %" in a.entries[0]["remark"] and a.screenshots[0]["outcome"] == "NO_LITTER_DETECTED"


def test_kill_switch_restores_full_frame(make_video, tmp_path, monkeypatch):
    monkeypatch.setenv("LDM_ROI", "off")
    a, _ = run(make_video, tmp_path, [(100, 30, 150, 80, 0.9)])
    assert [e["detectionStatus"] for e in a.entries] == ["litter_detected"] * 8
    assert a.roi == {"enabled": False} and "roi" not in a.screenshots[0]


# ---------------------------------------------------------------- S3 objects of a video
@needs_v3
def test_service_stores_pictures_and_csv_flat(make_video, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.service import app as appmod
    from tests.test_s3 import FakeS3

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no database")))
    monkeypatch.setattr(appmod, "_load_env", lambda: None)
    monkeypatch.setenv("LDM_S3_PREFIX", "roi_test/")
    monkeypatch.setenv("LDM_SETTINGS_JSON", json.dumps({"roi": {"exclude_people": False}}))
    monkeypatch.setenv("LDM_VALIDATION_JSON", json.dumps({"people_check": False}))
    monkeypatch.setattr(appmod, "_service", None)
    s = appmod.service()
    eng = FakeEngine([(100, 30, 150, 80, 0.9), (100, 250, 150, 300, 0.9)])
    eng.class_names = ["plastic_bag"]
    s._s3, s.engine, s.classes = FakeS3(), eng, None
    img = textured(street())
    video = make_video([img, cv2.flip(img, 1), img, img], repeat=10, fps=5.0, name=NAME)
    with TestClient(appmod.create_app()) as client, open(video, "rb") as f:
        r = client.post("/api/sampled/media", data={"auto_analyze": "true"},
                        files={"file": (NAME, f, "video/mp4")})
        assert r.status_code == 201, r.text
        jid = r.json()["job_id"]
        for _ in range(600):
            j = client.get(f"/api/sampled/jobs/{jid}").json()
            if j["state"] not in ("queued", "running"):
                break
            time.sleep(0.1)
        assert j["state"] == "done", j.get("error")
        folder = j["s3"]["folder"]
        assert sorted(s._s3.objs) == sorted([f"{folder}screenshot_0{n}.jpg" for n in range(1, 9)]
                                            + [j["s3"]["individual_csv"]])      # no originals / roi.json in S3
        f0 = j["frames"][0]
        assert f0["roi"]["applied"] and f0["roi"]["reliable"] and f0["roi"]["polygons"]
        assert f0["image_size"] == [640, 360]
        assert client.get(f0["original_url"]).content[:2] == b"\xff\xd8"         # original preview (in memory)
        # confirmed litter only from the pavement; the shelf box is excluded everywhere
        assert all(f["outcome"] == "LITTER_DETECTED" and f["counts"]["confirmed"] == 1 for f in j["frames"])
        csv = s._s3.objs[j["s3"]["individual_csv"]].decode()
        assert csv.count("1 litter object") == 8 and "outside the monitored pavement" not in csv
        h = client.get("/api/v1/health").json()
        assert h["roi"]["enabled"] and h["roi"]["mode"] == "filter"
