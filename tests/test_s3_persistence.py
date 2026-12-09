"""S3 persistence of analysis outputs (backend/service/documents.py) against an in-memory fake S3.

Layout (flat): {storeKey}/{MM-YYYY}/{DD-MM-YYYY}/litter-detection/{analysis_id}_screenshot_0N.jpg +
.../litter-detection/{analysis_id}.csv; the complete CSV is built on demand (not stored). The earlier
img/{analysis_id}/ + csv/{analysis_id}/ layout is still read."""
from __future__ import annotations

import base64
import csv
import datetime as dt
import hashlib
import io
import json

import pytest

from backend.service import documents as docs
from backend.services import daily_csv as dc
from tests.test_s3 import FakeS3

T = docs.Target("bucket", "ap-south-1", "svc_test/")
HEADER = ",".join(dc.COLUMNS)
DAY1 = dt.date(2026, 12, 1)
STORE = "cart_50"


def entries(video: str, day: str = "2026-11-19", n: int = 4, status: str = "clean") -> list[dict]:
    return [{"capturedAt": f"{day}T16:3{i}:00+05:30", "cameraId": "", "imageName": f"{video[:-4]}_s{i}.jpg",
             "litterClass": "", "confidenceScore": "", "detectionStatus": status, "remark": f"{status} remark",
             "storeName": "", "sourceFile": video} for i in range(1, n + 1)]


def shots(seed: str, n: int = 4) -> dict[int, bytes]:
    return {i: f"jpeg-{seed}-{i}".encode() for i in range(1, n + 1)}


def persist(s3, video: str, day: str = "2026-11-19", store: str = STORE, seed: str | None = None,
            status: str = "clean", n: int = 4, processing: dt.date = DAY1, analysed_at="2026-12-01T10:00:00+05:30"):
    es = entries(video, day, n, status)
    pics = shots(seed or video, n)
    ref = docs.analysis_ref(docs.input_ref(video, hashlib.sha256(video.encode()).hexdigest()),
                            docs.fingerprint(entries=es, store=(store, 50, ""), screenshots=pics))
    return docs.persist_analysis(s3, T, ref=ref, store_key=store, cart_id=50 if store else "", store_name="",
                                 entries=es, source={"key": video, "etag": "0" * 32, "lastModified": ""},
                                 screenshots=pics, analysed_at=analysed_at, day=processing)


BASE = "svc_test/50/12-2026/01-12-2026/litter-detection/"


def complete(s3, monkeypatch, day: dt.date = DAY1):
    monkeypatch.setattr(docs, "today", lambda: day)
    name, text, n = docs.complete_text(s3, T)
    return name, list(csv.DictReader(io.StringIO(text, newline=""))), n


def test_layout():
    ref = docs.input_ref("NVR 1/20261119_x (2).mp4", "ab" * 32)
    assert ref == "20261119_x__2_abababababab"
    aid = docs.analysis_ref(ref, "cd" * 32)
    assert aid == ref + "_cdcdcdcdcd"
    f = docs.folder(T, STORE, aid, DAY1)
    assert f == f"{BASE}{aid}_"
    assert docs.analysis_csv_key(f) == f"{BASE}{aid}.csv"
    for unresolved in ("", "cart_unassigned", "UNASSIGNED"):          # never filed under cart_unassigned
        with pytest.raises(docs.DocumentError, match="no store resolved"):
            docs.folder(T, unresolved, aid, DAY1)
    assert docs.parse_individual_key(T, f"{BASE}{aid}.csv") == {"store": "50", "ref": aid, "folder": f,
                                                                 "csv_folder": None}
    # the earlier img/ + csv/ layout is still read
    old_c = f"{BASE}csv/{aid}/"
    assert docs.parse_individual_key(T, old_c + "2026_11_19.csv") == {"store": "50", "ref": aid,
                                                                      "folder": f"{BASE}img/{aid}/",
                                                                      "csv_folder": old_c}
    assert docs.parse_individual_key(T, f"{BASE}csv/2026_12_01_complete.csv") is None
    assert docs.parse_individual_key(T, f"{BASE}2026_12_01_complete.csv") is None
    assert docs.parse_individual_key(T, f"{BASE}img/{aid}/2026_11_19.csv") is None
    assert docs.parse_individual_key(T, "svc_test/12-2026/01-12-2026/cart_unassigned/output_data/"
                                        "cart_unassigned_2026_12_01.csv") is None
    for bad in ("../x", "a/b", "litter-detection", "img", "csv"):
        with pytest.raises(docs.DocumentError):
            docs.folder(T, bad, aid, DAY1)


def test_pictures_and_one_csv_directly_in_the_folder(monkeypatch):
    s3 = FakeS3()
    for i, v in enumerate(("a.mp4", "b.mp4", "c.mp4", "d.mp4"), start=1):
        r = persist(s3, v)
        assert r["base"] == BASE
        mine = sorted(k for k in s3.objs if k.startswith(r["folder"][:-1]))
        assert mine == sorted([r["folder"] + f"screenshot_0{j}.jpg" for j in range(1, 5)] + [r["individual_csv"]])
        assert all("/" not in k[len(BASE):] for k in s3.objs)          # flat: no sub-folders at all
        assert r["individual_csv"] == r["folder"][:-1] + ".csv"
        ind = docs.parse(s3.objs[r["individual_csv"]].decode(), r["individual_csv"])
        assert len(ind) == 1 and len(ind[0]["entries"]) == 4 and ind[0]["sourceFiles"][0]["key"] == v
        assert ind[0]["storeKey"] == STORE and ind[0]["cartId"] == 50
        assert s3.objs[r["individual_csv"]].decode().startswith(HEADER + "\r\n")
        assert len(s3.objs) == 5 * i                                   # 4 pictures + 1 CSV per analysis
    assert not [k for k in s3.objs if "cart_unassigned" in k or k.endswith("_complete.csv")]
    name, rows, n = complete(s3, monkeypatch)
    assert name == "2026_12_01_complete.csv" and n == 16
    (row,) = rows                                                      # one store/day row, entries merged into it
    assert row["totalEntries"] == "16" and len(json.loads(row["sourceFiles"])) == 4
    assert len(s3.objs) == 20                                          # building the complete CSV writes nothing


def test_retry_is_idempotent_and_never_overwrites():
    s3 = FakeS3()
    first = persist(s3, "a.mp4")
    snapshot = dict(s3.objs)
    again = persist(s3, "a.mp4")                                    # retry / repeated submission, same results
    assert again["folder"] == first["folder"] and again["individual_existed"]
    assert s3.objs == snapshot                                      # nothing added, nothing rewritten


def test_reanalysis_with_changed_results_never_collides_or_overwrites(monkeypatch):
    s3 = FakeS3()
    first = persist(s3, "a.mp4", analysed_at="2026-12-01T10:00:00+05:30")
    snapshot = dict(s3.objs)
    second = persist(s3, "a.mp4", seed="with-roi", status="litter_detected", analysed_at="2026-12-01T11:00:00+05:30")
    assert second["folder"] != first["folder"]
    assert {k: s3.objs[k] for k in snapshot} == snapshot              # earlier outputs untouched
    _, rows, n = complete(s3, monkeypatch)
    assert n == 4 and {e["detectionStatus"] for e in json.loads(rows[0]["entries"])} == {"litter_detected"}
    with pytest.raises(docs.DocumentError, match="different content"):   # overwrite protection itself is kept
        docs.put_once(s3, T, first["folder"] + "screenshot_01.jpg", b"tampered", "image/jpeg")


def test_partial_upload_is_recovered_on_retry():
    s3 = FakeS3()
    es, pics = entries("a.mp4"), shots("a.mp4")
    ref = docs.analysis_ref(docs.input_ref("a.mp4", hashlib.sha256(b"a.mp4").hexdigest()),
                            docs.fingerprint(entries=es, store=(STORE, 50, ""), screenshots=pics))
    f = docs.folder(T, STORE, ref, DAY1)
    docs.put_once(s3, T, f + "screenshot_01.jpg", pics[1], "image/jpeg")    # crashed after one image
    r = persist(s3, "a.mp4")
    assert r["folder"] == f and not r["individual_existed"]
    assert len([k for k in s3.objs if k.startswith(f)]) == 4 and r["individual_csv"] in s3.objs


def test_images_and_videos_accumulate_in_one_complete_csv(monkeypatch):
    """1 image, 1 video, 1 image on an empty baseline -> the complete CSV holds 1, 5, 6 entries."""
    s3 = FakeS3()
    counts = []
    for name, n in (("first.jpg", 1), ("clip.mp4", 4), ("second.png", 1)):
        es = [{"capturedAt": "2026-12-01T09:00:00+05:30", "cameraId": "", "imageName": f"{name[:-4]}_{i}.jpg",
               "litterClass": "", "confidenceScore": "", "detectionStatus": "clean", "remark": "",
               "storeName": "", "sourceFile": name} for i in range(1, n + 1)]
        ref = docs.analysis_ref(docs.input_ref(name, "e" * 64), "f" * 64)
        r = docs.persist_analysis(s3, T, ref=ref, store_key=STORE, cart_id=50, store_name="", entries=es,
                                  source={"key": name, "etag": name, "lastModified": ""},
                                  screenshots=shots(name, n), analysed_at="2026-12-01T10:00:00+05:30", day=DAY1)
        counts.append(complete(s3, monkeypatch)[2])
        assert len(docs.parse(s3.objs[r["individual_csv"]].decode(), "x")[0]["entries"]) == n
    assert counts == [1, 5, 6]


def test_complete_spans_processing_days(monkeypatch):
    s3 = FakeS3()
    persist(s3, "a.mp4")
    persist(s3, "b.mp4", day="2026-11-20")
    day2 = DAY1 + dt.timedelta(days=1)
    r = persist(s3, "c.mp4", processing=day2)
    assert r["base"] == "svc_test/50/12-2026/02-12-2026/litter-detection/"
    name, got, n = complete(s3, monkeypatch, day2)
    assert name == "2026_12_02_complete.csv" and n == 12
    assert [(r["date"][:10], r["totalEntries"]) for r in got] == [("2026-11-19", "8"), ("2026-11-20", "4")]


def test_complete_keeps_records_of_an_earlier_stored_complete_csv(monkeypatch):
    """Consolidated legacy records live only in a complete CSV stored by the earlier layout: they are kept."""
    s3 = FakeS3()
    persist(s3, "a.mp4")
    key = docs.complete_key(T, STORE, DAY1)
    rows: list = []
    docs.merge_analysis(rows, store_key=STORE, cart_id=50, store_name="", entries=entries("legacy.mp4", "2026-10-29"),
                        source={"key": "legacy.mp4", "etag": "", "lastModified": ""}, now="2026-12-01T12:00:00+05:30")
    body = dc.to_csv(rows).encode()
    s3.put_object(Bucket="bucket", Key=key, Body=body, ContentType="text/csv",
                  ChecksumSHA256=base64.b64encode(hashlib.sha256(body).digest()).decode())
    persist(s3, "b.mp4", processing=DAY1 + dt.timedelta(days=1))
    for day in (DAY1, DAY1 + dt.timedelta(days=3)):
        _, got, n = complete(s3, monkeypatch, day)
        assert n == 12 and {s["key"] for r in got for s in json.loads(r["sourceFiles"])} == \
            {"a.mp4", "legacy.mp4", "b.mp4"}


def test_earlier_layout_analyses_are_still_counted(monkeypatch):
    s3 = FakeS3()
    persist(s3, "a.mp4")
    es = entries("old.mp4", "2026-11-18")
    body = docs.individual_csv(store_key=STORE, cart_id=50, store_name="", entries=es,
                               source={"key": "old.mp4", "etag": "", "lastModified": ""},
                               analysed_at="2026-11-30T10:00:00+05:30", synced_at="2026-11-30T10:00:00+05:30").encode()
    docs.put_once(s3, T, "svc_test/50/11-2026/30-11-2026/litter-detection/csv/old_x/2026_11_18.csv", body, "text/csv")
    assert len(docs.list_individual(s3, T, STORE)) == 2
    assert complete(s3, monkeypatch)[2] == 8


def test_unresolved_store_stores_nothing():
    s3 = FakeS3()
    with pytest.raises(docs.DocumentError, match="no store resolved"):
        persist(s3, "a.mp4", store="")
    assert s3.objs == {}


def test_rebuild_applies_analyses_in_order_latest_wins():
    s3 = FakeS3()
    persist(s3, "a.mp4", analysed_at="2026-12-01T10:00:00+05:30")
    persist(s3, "a.mp4", seed="v2", status="litter_detected", analysed_at="2026-12-01T12:00:00+05:30")
    rows = docs.rebuild_rows(s3, T, store=STORE)
    (row,) = rows
    assert len(row["entries"]) == 4 and {e["detectionStatus"] for e in row["entries"]} == {"litter_detected"}


def test_other_stores_keep_their_own_folders(monkeypatch):
    s3 = FakeS3()
    persist(s3, "a.mp4")
    r = persist(s3, "b.mp4", store="store_12")
    assert r["folder"].startswith("svc_test/store_12/")
    _, rows, n = complete(s3, monkeypatch)
    assert n == 8 and sorted(r["storeKey"] for r in rows) == [STORE, "store_12"]


def test_writes_stay_inside_the_prefix():
    s3 = FakeS3()
    with pytest.raises(docs.DocumentError, match="outside the prefix"):
        docs.put_once(s3, T, "other/x.jpg", b"x", "image/jpeg")
