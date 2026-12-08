"""Precision programme 2026-12-06 (docs/LDM_PRECISION_AUDIT_2026_12_06.md): validation rules, frame integrity, camera
calibration + identification, binary outcomes, the six-column report, dashboard and alerts."""
from __future__ import annotations

import csv
import io
import json
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.detection.types import CONFIRMED, REJECTED, Detection
from backend.sampling.frame_quality import integrity_problem
from backend.service import report as rp
from backend.service import roi as service_roi
from backend.service import validation as val
from backend.service.annotate import annotate
from backend.services import roi_service as rs
from tests.conftest import FIXTURE_IMAGE, needs_v3
from tests.test_roi_service import FakeEngine, FakeSeg, street

W, H = 1280, 720
SIX = "store_id,camera_id,timestamp,litter_class,confidence_score,detection_status"


def det(box, cls="food_wrapper", conf=0.8) -> Detection:
    d = Detection(list(map(float, box)), 0, cls, conf)
    d.status = CONFIRMED
    return d


def pic(dets, idx=1) -> val.Picture:
    return val.Picture(idx, np.zeros((H, W, 3), np.uint8), dets)


# ---------------------------------------------------------------- validation rules
def test_frame_edge_and_joint_slivers_are_rejected_compact_litter_kept():
    edge = det([0, 300, 60, 340], conf=0.77)                       # touches the left border
    sliver = det([400, 500, 520, 530], conf=0.62)                  # aspect 4: tile joint
    sure_sliver = det([600, 500, 720, 530], conf=0.75)             # very confident: shape never rejects it
    bottle = det([800, 500, 920, 530], cls="plastic_bottle", conf=0.62)   # elongated class, exempt
    wrapper = det([300, 400, 340, 430], conf=0.60)                 # compact
    p = pic([edge, sliver, sure_sliver, bottle, wrapper])
    val.validate([p], val.Rules(people_check=False))
    assert edge.reason == val.FRAME_EDGE and sliver.reason == val.JOINT
    assert {id(d) for d in p.validated} == {id(sure_sliver), id(bottle), id(wrapper)}


def test_threshold_needs_persistence_below_the_single_threshold():
    weak_static = [det([300, 400, 340, 430], conf=0.45), det([301, 401, 341, 431], conf=0.30)]
    weak_once = det([700, 400, 740, 430], conf=0.50)
    p1, p2 = pic([weak_static[0], weak_once], 1), pic([weak_static[1]], 2)
    val.validate([p1, p2], val.Rules(people_check=False))
    assert weak_static[0].status == CONFIRMED                      # 0.45 + seen again in screenshot 2
    assert weak_once.status == REJECTED and weak_once.reason == val.BELOW
    assert weak_static[1].status == REJECTED                       # 0.30 is below every threshold
    lone = det([300, 400, 340, 430], conf=0.45)
    val.validate([pic([lone])], val.Rules(people_check=False))
    assert lone.reason == val.BELOW                                 # single picture: needs 0.55


def test_people_rule_runs_only_when_a_box_is_left_and_rejects_boxes_on_people():
    calls = []

    def people(img):
        calls.append(1)
        return [[280, 380, 360, 460]]
    on_person = det([300, 400, 340, 430], conf=0.9)
    free = det([700, 400, 740, 430], conf=0.9)
    p = pic([on_person, free])
    val.validate([p], val.Rules(), people)
    assert on_person.reason == val.ON_PERSON and free.status == CONFIRMED and calls == [1]
    clean = pic([det([700, 400, 740, 430], conf=0.2)])
    val.validate([clean], val.Rules(), people)
    assert calls == [1]                                            # nothing left -> the person model never ran


def test_duplicate_boxes_on_one_object_count_once():
    a, b = det([300, 400, 340, 430], conf=0.8), det([302, 401, 338, 429], "paper", 0.7)
    p = pic([a, b])
    val.validate([p], val.Rules(people_check=False))
    assert [d.cls_name for d in p.validated] == ["food_wrapper"] and b.reason == val.DUPLICATE


def test_no_colour_rule_grey_litter_is_judged_like_any_other():
    grey = det([300, 400, 340, 430], "plastic_piece", 0.6)
    p = val.Picture(1, np.full((H, W, 3), 128, np.uint8), [grey])
    val.validate([p], val.Rules(people_check=False))
    assert grey.status == CONFIRMED


def test_rules_from_env(monkeypatch):
    monkeypatch.setenv("LDM_VALIDATION_JSON", json.dumps({"single_threshold": 0.7, "bogus": 1}))
    r = val.Rules.from_env()
    assert r.single_threshold == 0.7 and r.persistent_threshold == 0.40


# ---------------------------------------------------------------- frame integrity
def test_integrity_flags_decoder_damage_not_real_pictures():
    real = cv2.imread(str(FIXTURE_IMAGE))
    assert integrity_problem(real) is None
    magenta = real.copy()
    magenta[real.shape[0] // 5:] = (230, 40, 230)                  # BGR saturated magenta over 80 %
    assert "colour garbage" in integrity_problem(magenta)
    smear = real.copy()
    h = real.shape[0]
    grad = np.linspace(200, 250, real.shape[1], dtype=np.float32)[None, :, None]
    smear[h // 4:] = np.broadcast_to(grad, (h - h // 4, real.shape[1], 3)).astype(np.uint8)
    assert "no image detail" in integrity_problem(smear)
    assert "blank" in integrity_problem(np.full((360, 640, 3), 40, np.uint8))


# ---------------------------------------------------------------- calibration + identification
def textured(img, sigma=6.0, seed=3):
    n = np.random.default_rng(seed).normal(0, sigma, img.shape[:2])[..., None]
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def other_view():
    rng = np.random.default_rng(9)
    img = np.clip(rng.normal(110, 30, (36, 64, 3)), 0, 255).astype(np.uint8)
    return cv2.resize(img, (640, 360), interpolation=cv2.INTER_CUBIC)


PAVEMENT = [{"points": [[0.02, 0.45], [0.98, 0.45], [0.98, 0.98], [0.02, 0.98]], "holes": []}]


def calibrated_store(tmp_path, img):
    store = rs.RoiStore(tmp_path / "camera_roi.json")
    store.put("CAM_A", {"polygons": PAVEMENT, "source": "manual", "frame_signature": rs.frame_signature(img),
                        "frame_size": [640, 360]})
    store.put("CAM_AUTO", {"polygons": PAVEMENT, "source": "auto", "frame_signature": rs.frame_signature(img)})
    return store


def test_identify_recognises_the_calibrated_camera_only(tmp_path):
    img = textured(street())
    store = calibrated_store(tmp_path, img)
    assert set(service_roi.calibrated(store)) == {"CAM_A"}         # auto records are not calibrations
    cam, sim = service_roi.identify(store, [textured(street(), seed=4)])
    assert cam == "CAM_A" and sim > 0.9
    assert service_roi.identify(store, [other_view()])[0] is None


def test_resolve_uses_the_calibrated_polygons_without_segmentation(tmp_path, monkeypatch):
    monkeypatch.setenv("LDM_ROI", "on")
    seg = FakeSeg()
    rs.set_segmenter(seg)
    try:
        from backend.core.settings import merged_settings
        s = merged_settings({"roi": service_roi.SERVICE_ROI}, {})
        img = textured(street())
        v = service_roi.resolve({1: img, 2: img}, "", s, calibrated_store(tmp_path, img))
        assert v.camera_id == "CAM_A" and v.active and v.reliable and v.ctx.source == "manual"
        assert v.ctx.polygons == PAVEMENT and seg.calls == 0
        assert "calibrated ROI of camera CAM_A" in v.note()
    finally:
        rs.set_segmenter(None)


def test_service_roi_excludes_the_road():
    assert "road" not in service_roi.SERVICE_ROI["ground_classes"]


# ---------------------------------------------------------------- annotation
def test_annotation_is_a_copy_and_shows_only_the_binary_status():
    img = cv2.imread(str(FIXTURE_IMAGE))
    before = img.copy()
    clean = annotate(img, [])
    litter = annotate(img, [det([300, 300, 340, 330], conf=0.72)], polygons=PAVEMENT)
    err = annotate(img, [], error="corrupted frame")
    assert np.array_equal(img, before)                              # the source is never altered
    m = max(6, round(min(img.shape[:2]) * 0.015))                   # the summary tag sits in the top-left corner
    y, x = m + 8, m + 2
    assert tuple(clean[y, x]) == (74, 163, 22)                      # green "NO LITTER FOUND"
    assert tuple(litter[y, x]) == (0, 72, 255)                      # red-orange "LITTER FOUND – 1 ITEM"
    assert tuple(err[y, x]) == (64, 64, 64)


def test_annotation_tags_stay_inside_and_do_not_overlap():
    img = cv2.imread(str(FIXTURE_IMAGE))
    h, w = img.shape[:2]
    # boxes touching the corners and two boxes on top of each other
    dets = [det([0, 0, 30, 30]), det([w - 30, h - 30, w - 1, h - 1]), det([200, 200, 240, 230]),
            det([205, 205, 245, 235])]
    out = annotate(img, dets)
    assert out.shape == img.shape
    from backend.service import annotate as A
    p = A._Painter(img)
    rects = []
    for i, d in enumerate(sorted(dets, key=lambda d: (d.bbox[0], d.bbox[1])), start=1):
        tw, th, _pad = A._label_rect(p, f"Litter {i}", p.tag_px)
        x1, y1, x2, y2 = (int(v) for v in d.bbox)
        r = A._place([(x1, y1 - th), (x1, y2 + 1), (x2 - tw, y1 - th), (x1, y1)], tw, th, w, h, rects or [(0, 0, 1, 1)])
        assert 0 <= r[0] and 0 <= r[1] and r[2] <= w and r[3] <= h
        assert not any(A._overlaps(r, q) for q in rects)
        rects.append(r)


# ---------------------------------------------------------------- six-column report, dashboard, alerts
def entry(status, remark, img="v_s1.jpg", cam="CAM_A", at="2026-12-05T10:00:00+05:30", cls="", conf=""):
    return {"capturedAt": at, "cameraId": cam, "imageName": img, "litterClass": cls, "confidenceScore": conf,
            "detectionStatus": status, "remark": remark, "storeName": "", "sourceFile": "v.mp4"}


ENTRIES = [
    entry("litter_detected", "2 litter objects: food_wrapper 72.10, paper 61.00; monitored pavement: calibrated ROI",
          "v_s1.jpg", cls="food_wrapper", conf="72.10"),
    entry("clean", "no litter detected by the model", "v_s2.jpg"),
    entry("view_blocked", "view blocked: corrupted frame: 80% decoder colour garbage", "v_s3.jpg"),
    entry("clean", "no litter detected by the model; time source: analysis date 2026-12-05 (NOT a recording "
                   "timestamp)", "v_s4.jpg", at="2026-12-05T00:00:00+05:30"),
]


def test_report_rows_and_csv():
    rows = rp.entries_report_rows(ENTRIES, "cart_50")
    assert [(r["litter_class"], r["confidence_score"], r["detection_status"]) for r in rows] == [
        ("food_wrapper", "72.10", "LITTER_DETECTED"), ("paper", "61.00", "LITTER_DETECTED"),
        ("", "", "NO_LITTER_DETECTED"), ("", "", "NO_LITTER_DETECTED")]
    assert {r["timestamp"] for r in rows} == {"2026-12-05T10:00:00+05:30", "2026-12-05"}   # no invented time
    text = rp.to_csv(rows)
    assert text.splitlines()[0] == SIX
    parsed = list(csv.DictReader(io.StringIO(text)))
    assert len(parsed) == 4 and {r["detection_status"] for r in parsed} == {"LITTER_DETECTED", "NO_LITTER_DETECTED"}
    assert all(r["store_id"] == "cart_50" and r["camera_id"] == "CAM_A" for r in parsed)


def test_dashboard_and_alerts_from_validated_records():
    data = [("a1", "k1", [{"storeKey": "cart_50", "createdAt": "2026-12-05T10:00:00Z", "entries": ENTRIES}]),
            ("a2", "k2", [{"storeKey": "cart_50", "createdAt": "2026-12-05T11:00:00Z",
                           "entries": [entry("clean", "no litter detected by the model", "w_s1.jpg", cam="CAM_B")
                                       | {"sourceFile": "w.mp4"}]}]),
            ("a3", "k3", [{"storeKey": "cart_50", "createdAt": "2026-12-05T12:00:00Z",
                           "entries": [entry("view_blocked", "view blocked: unreadable", "x_s1.jpg")
                                       | {"sourceFile": "x.mp4"}]}])]
    recs = rp.latest_records(data)
    d = rp.dashboard(recs)
    assert (d["total_analyses"], d["litter_analyses"], d["clean_analyses"], d["error_analyses"]) == (3, 1, 1, 1)
    assert d["validated_litter_objects"] == 2 and d["clean_percentage"] == 50.0
    assert d["class_distribution"] == [{"litter_class": "food_wrapper", "count": 1}, {"litter_class": "paper", "count": 1}]
    assert {c["camera_id"]: c["litter_analyses"] for c in d["by_camera"]} == {"CAM_A": 1, "CAM_B": 0}
    assert d["daily"][0]["period"] == "2026-12-05" and d["weekly"][0]["period"] == "2026-W49"
    al = rp.alerts(recs)
    assert len(al) == 1 and al[0]["litter_count"] == 2 and al[0]["analysis_id"] == "a1"
    assert rp.select(recs, camera="CAM_B")[0]["outcome"] == rp.CLEAN
    assert rp.select(recs, date_from="2026-12-06") == []


def test_reanalysis_counts_once_latest_wins():
    old = ("a1", "k1", [{"storeKey": "s", "createdAt": "2026-12-05T10:00:00Z", "entries": [ENTRIES[0]]}])
    new = ("a2", "k2", [{"storeKey": "s", "createdAt": "2026-12-05T11:00:00Z",
                         "entries": [entry("clean", "no litter detected by the model", "v_s1.jpg")]}])
    recs = rp.latest_records([old, new])
    assert len(recs) == 1 and recs[0]["outcome"] == rp.CLEAN and recs[0]["analysis_id"] == "a2"


# ---------------------------------------------------------------- live service: calibrate once, reused
@needs_v3
def test_calibrate_camera_then_recognised_and_reported(make_video, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from backend.service import app as appmod
    from tests.test_s3 import FakeS3

    monkeypatch.setenv("LDM_ROI", "on")
    rs.set_segmenter(FakeSeg())
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no database")))
    monkeypatch.setattr(appmod, "_load_env", lambda: None)
    monkeypatch.setenv("LDM_S3_PREFIX", "precision_test/")
    monkeypatch.setenv("LDM_ROI_STORE", str(tmp_path / "camera_roi.json"))
    monkeypatch.setenv("LDM_VALIDATION_JSON", json.dumps({"people_check": False}))
    monkeypatch.setattr(appmod, "_service", None)
    try:
        s = appmod.service()
        eng = FakeEngine([(100, 30, 150, 80, 0.9), (300, 250, 340, 280, 0.9)])   # shelf box + pavement box
        eng.class_names = ["plastic_bag"]
        s._s3, s.engine, s.classes = FakeS3(), eng, None

        def run(client, img, name):
            v = make_video([img, cv2.flip(img, 0), img, img], repeat=10, fps=5.0, name=name)
            with open(v, "rb") as f:
                r = client.post("/api/sampled/media", files={"file": (name, f, "video/mp4")})
            assert r.status_code == 201, r.text
            for _ in range(600):
                j = client.get(f"/api/sampled/jobs/{r.json()['job_id']}").json()
                if j["state"] not in ("queued", "running"):
                    return j
                time.sleep(0.1)
            raise AssertionError("not finished")

        img = textured(street())
        with TestClient(appmod.create_app()) as client:
            j1 = run(client, img, "20261119_20261119163013_20261119163021_163013.mp4")
            assert j1["state"] == "done", j1.get("error")
            assert j1["summary"]["overall_analysis_status"] in ("LITTER_DETECTED", "NO_LITTER_DETECTED", "ERROR")
            bad = client.put("/api/cameras/CAM_A/roi", json={"polygons": [[[0, 0], [1, 0]]], "job_id": j1["id"]})
            assert bad.status_code == 422
            r = client.put("/api/cameras/CAM_A/roi", json={"polygons": PAVEMENT, "job_id": j1["analysis_id"],
                                                          "idx": 1, "note": "test"})
            assert r.status_code == 200, r.text
            assert r.json()["calibrated"] and r.json()["polygons"] == PAVEMENT
            assert [c["camera_id"] for c in client.get("/api/cameras").json()["cameras"]] == ["CAM_A"]
            # a later upload of the same camera, no camera id given: recognised, calibrated pavement reused
            j2 = run(client, textured(street(), seed=5), "20261119_20261119170000_20261119170008_170000.mp4")
            assert j2["state"] == "done", j2.get("error")
            assert j2["camera_id"] == "CAM_A" and j2["roi"]["camera_id"] == "CAM_A"
            assert j2["roi"]["source"] == "manual"
            f = j2["frames"][0]
            assert f["outcome"] == "LITTER_DETECTED" and f["litter_count"] == 1      # shelf box excluded
            assert j2["summary"]["overall_analysis_status"] == "LITTER_DETECTED"
            assert "possible_litter_objects" not in j2["summary"] and "review_required" not in j2["summary"]
            rep = client.get(f"/api/detect/video/{j2['id']}/report", params={"format": "csv"}).text
            lines = rep.splitlines()
            assert lines[0] == SIX and all(ln.split(",")[1] == "CAM_A" for ln in lines[1:])
            dash = client.get("/api/dashboard", params={"camera": "CAM_A"}).json()
            assert dash["litter_analyses"] == 1 and dash["validated_litter_objects"] == len(j2["frames"])
            assert "CAM_A" in dash["options"]["cameras"]
            al = client.get("/api/alerts").json()
            assert al["total"] >= 4 and all(a["camera_id"] == "CAM_A" for a in al["alerts"][:4])
            doc = client.get("/api/results/document.csv").text.splitlines()
            assert doc[0] == SIX and not any("REVIEW" in ln or "POSSIBLE" in ln for ln in doc)
            assert client.delete("/api/cameras/CAM_A/roi").json()["deleted"]
    finally:
        rs.set_segmenter(None)
