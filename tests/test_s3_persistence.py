"""S3 persistence of analysis outputs (backend/service/documents.py) against an in-memory fake S3.

Layout (flat): {MM-YYYY}/{DD-MM-YYYY}/{storeKey}/litter-detection/{analysis_id}_screenshot_0N.jpg + ONE
.../litter-detection/YYYY_MM_DD.csv per folder with every processed file of the day; the complete CSV is built on
demand (not stored). The earlier layouts (img/ + csv/ folders, one CSV per analysis) are still read."""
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


BASE = "svc_test/12-2026/01-12-2026/50/litter-detection/"
DAY_CSV = BASE + "2026_12_01.csv"


def complete(s3, monkeypatch, day: dt.date = DAY1):
    monkeypatch.setattr(docs, "today", lambda: day)
    name, text, n = docs.complete_text(s3, T)
    return name, list(csv.DictReader(io.StringIO(text, newline=""))), n


def day_rows(s3, key: str = DAY_CSV):
    return docs.parse(s3.objs[key].decode(), key)


def day_entries(s3, key: str = DAY_CSV):
    return [e for r in day_rows(s3, key) for e in r["entries"]]


def test_layout():
    ref = docs.input_ref("NVR 1/20261119_x (2).mp4", "ab" * 32)
    assert ref == "20261119_x__2_abababababab"
    aid = docs.analysis_ref(ref, "cd" * 32)
    assert aid == ref + "_cdcdcdcdcd"
    assert docs.folder(T, STORE, aid, DAY1) == f"{BASE}{aid}_"
    assert docs.day_csv_key(T, STORE, DAY1) == DAY_CSV
    assert docs.parse_day_key(T, DAY_CSV) == {"store": "50", "base": BASE, "day": DAY1}
    assert docs.parse_day_key(T, BASE + "2026_12_02.csv") is None          # the file's date must be its folder's
    assert docs.parse_individual_key(T, DAY_CSV) is None                    # the day CSV is not one analysis
    for unresolved in ("", "cart_unassigned", "UNASSIGNED"):
        with pytest.raises(docs.DocumentError, match="no store resolved"):
            docs.folder(T, unresolved, aid, DAY1)
    # earlier layouts are still read
    assert docs.parse_individual_key(T, f"{BASE}{aid}.csv")["folder"] == f"{BASE}{aid}_"
    old_c = f"{BASE}csv/{aid}/"
    assert docs.parse_individual_key(T, old_c + "2026_11_19.csv")["folder"] == f"{BASE}img/{aid}/"
    assert docs.parse_individual_key(T, f"{BASE}csv/2026_12_01_complete.csv") is None
    for bad in ("../x", "a/b", "litter-detection", "img", "csv"):
        with pytest.raises(docs.DocumentError):
            docs.folder(T, bad, aid, DAY1)


def test_one_csv_for_every_processed_file_of_the_folder(monkeypatch):
    s3 = FakeS3()
    for i, v in enumerate(("a.mp4", "b.mp4", "c.jpg", "d.mp4"), start=1):
        r = persist(s3, v)
        assert r["base"] == BASE and r["individual_csv"] == DAY_CSV and not r["individual_existed"]
        assert sorted(k for k in s3.objs if k.startswith(r["folder"])) == \
            [r["folder"] + f"screenshot_0{j}.jpg" for j in range(1, 5)]
        assert [k for k in s3.objs if k.endswith(".csv")] == [DAY_CSV]   # one CSV, no per-image CSV
        assert all("/" not in k[len(BASE):] for k in s3.objs)            # flat: no sub-folders
        assert len(day_entries(s3)) == 4 * i                             # 4, 8, 12, 16
    (row,) = day_rows(s3)                                                # one store/day row, entries merged into it
    assert row["storeKey"] == STORE and row["cartId"] == 50 and len(row["sourceFiles"]) == 4
    assert s3.objs[DAY_CSV].decode().startswith(",".join(docs.DAY_COLUMNS) + "\r\n")
    assert {e["sourceFile"] for e in row["entries"]} == {"a.mp4", "b.mp4", "c.jpg", "d.mp4"}
    _, rows, n = complete(s3, monkeypatch)
    assert n == 16 and len(s3.objs) == 17                               # the complete CSV is not stored


def test_retry_is_idempotent_and_never_rewrites():
    s3 = FakeS3()
    first = persist(s3, "a.mp4")
    snapshot = dict(s3.objs)
    again = persist(s3, "a.mp4")                                    # retry / repeated submission, same results
    assert again["folder"] == first["folder"] and again["individual_existed"]
    assert s3.objs == snapshot


def test_reanalysis_replaces_that_files_entries_only():
    s3 = FakeS3()
    persist(s3, "a.mp4", analysed_at="2026-12-01T10:00:00+05:30")
    persist(s3, "b.mp4")
    second = persist(s3, "a.mp4", seed="v2", status="litter_detected", n=2,
                     analysed_at="2026-12-01T11:00:00+05:30")       # fewer screenshots this time
    assert second["day_csv"]["removed"] == 2 and not second["individual_existed"]
    es = day_entries(s3)
    assert len(es) == 6                                            # a: its 2 latest entries, b: 4 - never twice
    assert {e["detectionStatus"] for e in es if e["sourceFile"] == "a.mp4"} == {"litter_detected"}
    assert {e["detectionStatus"] for e in es if e["sourceFile"] == "b.mp4"} == {"clean"}
    with pytest.raises(docs.DocumentError, match="different content"):   # picture overwrite protection is kept
        docs.put_once(s3, T, second["folder"] + "screenshot_01.jpg", b"tampered", "image/jpeg")


def test_remove_previous_deletes_earlier_pictures_never_the_day_csv():
    s3 = FakeS3()
    first = persist(s3, "a.mp4")
    persist(s3, "b.mp4")
    second = persist(s3, "a.mp4", seed="v2")
    ref = second["folder"][len(BASE):-1]
    gone = docs.remove_previous(s3, T, store_key=STORE, day=DAY1, file_name="a.mp4", keep=ref)
    assert sorted(gone) == [first["folder"] + f"screenshot_0{j}.jpg" for j in range(1, 5)]
    assert DAY_CSV in s3.objs and len(day_entries(s3)) == 8
    # a per-analysis CSV of the earlier layout is removed even for the analysis kept (the day CSV replaces it)
    s3.objs[second["folder"][:-1] + ".csv"] = b"old"
    assert docs.remove_previous(s3, T, store_key=STORE, day=DAY1, file_name="a.mp4", keep=ref) ==         [second["folder"][:-1] + ".csv"]
    assert DAY_CSV in s3.objs


def test_partial_upload_is_recovered_on_retry():
    s3 = FakeS3()
    es, pics = entries("a.mp4"), shots("a.mp4")
    ref = docs.analysis_ref(docs.input_ref("a.mp4", hashlib.sha256(b"a.mp4").hexdigest()),
                            docs.fingerprint(entries=es, store=(STORE, 50, ""), screenshots=pics))
    f = docs.folder(T, STORE, ref, DAY1)
    docs.put_once(s3, T, f + "screenshot_01.jpg", pics[1], "image/jpeg")    # crashed after one image
    r = persist(s3, "a.mp4")
    assert r["folder"] == f and not r["individual_existed"]
    assert len([k for k in s3.objs if k.startswith(f)]) == 4 and len(day_entries(s3)) == 4


def test_each_day_folder_has_its_own_csv_and_complete_spans_them(monkeypatch):
    s3 = FakeS3()
    persist(s3, "a.mp4")
    persist(s3, "b.mp4", day="2026-11-20")
    day2 = DAY1 + dt.timedelta(days=1)
    r = persist(s3, "c.mp4", processing=day2)
    assert r["individual_csv"] == "svc_test/12-2026/02-12-2026/50/litter-detection/2026_12_02.csv"
    assert len(day_entries(s3)) == 8 and len(day_entries(s3, r["individual_csv"])) == 4
    name, got, n = complete(s3, monkeypatch, day2)
    assert name == "2026_12_02_complete.csv" and n == 12
    assert [(r["date"][:10], r["totalEntries"]) for r in got] == [("2026-11-19", "8"), ("2026-11-20", "4")]


def test_complete_keeps_records_of_the_earlier_layouts(monkeypatch):
    s3 = FakeS3()
    persist(s3, "a.mp4")
    rows: list = []                                                 # a stored complete CSV of the earlier layout
    docs.merge_analysis(rows, store_key=STORE, cart_id=50, store_name="", entries=entries("legacy.mp4", "2026-10-29"),
                        source={"key": "legacy.mp4", "etag": "", "lastModified": ""}, now="2026-12-01T12:00:00+05:30")
    body = dc.to_csv(rows).encode()
    s3.put_object(Bucket="bucket", Key=docs.complete_key(T, STORE, DAY1), Body=body, ContentType="text/csv",
                  ChecksumSHA256=base64.b64encode(hashlib.sha256(body).digest()).decode())
    es = entries("old.mp4", "2026-11-18")                           # one CSV per analysis (earlier layout)
    old = docs.individual_csv(store_key=STORE, cart_id=50, store_name="", entries=es,
                              source={"key": "old.mp4", "etag": "", "lastModified": ""},
                              analysed_at="2026-11-30T10:00:00+05:30", synced_at="2026-11-30T10:00:00+05:30").encode()
    docs.put_once(s3, T, "svc_test/50/11-2026/30-11-2026/litter-detection/csv/old_x/2026_11_18.csv", old, "text/csv")
    for day in (DAY1, DAY1 + dt.timedelta(days=3)):
        _, got, n = complete(s3, monkeypatch, day)
        assert n == 12 and {s["key"] for r in got for s in json.loads(r["sourceFiles"])} == \
            {"a.mp4", "legacy.mp4", "old.mp4"}


def test_results_are_month_day_cart_and_the_earlier_cart_first_order_is_still_read(monkeypatch):
    """Written: {MM-YYYY}/{DD-MM-YYYY}/{cart}/litter-detection/. A day CSV stored earlier under
    {cart}/{MM-YYYY}/{DD-MM-YYYY}/litter-detection/ is still found (same store) and counted in the complete CSV."""
    s3 = FakeS3()
    r = persist(s3, "a.mp4")
    assert r["individual_csv"] == "svc_test/12-2026/01-12-2026/50/litter-detection/2026_12_01.csv"
    old_key = "svc_test/50/11-2026/28-11-2026/litter-detection/2026_11_28.csv"     # earlier store-first order
    rows: list = []
    docs.merge_analysis(rows, store_key=STORE, cart_id=50, store_name="", entries=entries("old.mp4", "2026-11-28"),
                        source={"key": "old.mp4", "etag": "", "lastModified": ""}, now="2026-11-28T12:00:00+05:30")
    docs.put_once(s3, T, old_key, dc.to_csv(rows).encode(), "text/csv")
    assert docs.parse_day_key(T, old_key)["store"] == "50"
    assert docs.parse_day_key(T, r["individual_csv"])["store"] == "50"
    assert docs.parse_day_key(T, "svc_test/11-2026/01-12-2026/50/litter-detection/2026_12_01.csv") is None  # month != day
    assert docs.list_day_csvs(s3, T, STORE) == [old_key, r["individual_csv"]]
    _, got, n = complete(s3, monkeypatch)
    assert n == 8 and {s["key"] for r in got for s in json.loads(r["sourceFiles"])} == {"a.mp4", "old.mp4"}


def test_split_by_source_and_ref_for_source():
    s3 = FakeS3()
    ra, rb = persist(s3, "a.mp4"), persist(s3, "b.jpg", n=1)
    parts = docs.split_by_source(day_rows(s3))
    assert sorted(parts) == ["a.mp4", "b.jpg"] and len(parts["a.mp4"][0]["entries"]) == 4
    assert [x["key"] for x in parts["b.jpg"][0]["sourceFiles"]] == ["b.jpg"]
    pics = {ra["folder"][len(BASE):-1]: "1", rb["folder"][len(BASE):-1]: "1"}
    assert docs.ref_for_source("a.mp4", pics) == ra["folder"][len(BASE):-1]
    assert docs.ref_for_source("zz.jpg", pics, "AB" * 16).startswith("zz_abababababab_")   # no picture stored


def test_unresolved_store_stores_nothing():
    s3 = FakeS3()
    with pytest.raises(docs.DocumentError, match="no store resolved"):
        persist(s3, "a.mp4", store="")
    assert s3.objs == {}


def test_other_stores_keep_their_own_folders(monkeypatch):
    s3 = FakeS3()
    persist(s3, "a.mp4")
    r = persist(s3, "b.mp4", store="store_12")
    assert r["individual_csv"] == "svc_test/12-2026/01-12-2026/store_12/litter-detection/2026_12_01.csv"
    _, rows, n = complete(s3, monkeypatch)
    assert n == 8 and sorted(r["storeKey"] for r in rows) == [STORE, "store_12"]


def test_concurrent_writer_is_never_overwritten():
    s3 = FakeS3()
    persist(s3, "a.mp4")
    real_put = s3.put_object
    raced = {"done": False}

    def racing_put(**kw):                    # another process merges b.mp4 into the day CSV just before our write
        if kw["Key"] == DAY_CSV and not raced["done"]:
            raced["done"] = True
            rs = docs.parse(s3.objs[DAY_CSV].decode(), DAY_CSV)
            docs.merge_analysis(rs, store_key=STORE, cart_id=50, store_name="", entries=entries("b.mp4"),
                                source={"key": "b.mp4", "etag": "1" * 32, "lastModified": ""},
                                now="2026-12-01T10:00:01+05:30")
            body = dc.to_csv(rs).encode()
            real_put(Bucket="bucket", Key=DAY_CSV, Body=body, ContentType="text/csv",
                     ChecksumSHA256=base64.b64encode(hashlib.sha256(body).digest()).decode(),
                     IfMatch=s3.etags[DAY_CSV])
        return real_put(**kw)

    s3.put_object = racing_put
    r = persist(s3, "c.mp4")
    (row,) = day_rows(s3)
    assert {s["key"] for s in row["sourceFiles"]} == {"a.mp4", "b.mp4", "c.mp4"} and len(row["entries"]) == 12
    assert r["day_csv"]["attempts"] == 2


def test_malformed_day_csv_is_left_untouched():
    s3 = FakeS3()
    s3.objs[DAY_CSV], s3.etags[DAY_CSV] = b"a,b\r\n1,2\r\n", '"x"'
    with pytest.raises(docs.DocumentError, match="different header"):
        persist(s3, "a.mp4")
    assert s3.objs[DAY_CSV] == b"a,b\r\n1,2\r\n"
    with pytest.raises(docs.DocumentError, match="outside the prefix"):
        docs.put_once(s3, T, "other/x.jpg", b"x", "image/jpeg")


def test_day_csv_is_one_row_per_image_in_the_requested_format():
    s3 = FakeS3()
    es = [{"capturedAt": "2026-12-09T15:32:06+05:30", "cameraId": "", "imageName": "counter_f9863df608be4571_1.jpg",
           "litterClass": "", "confidenceScore": "", "detectionStatus": "clean",
           "remark": "no litter detected by the model; pavement not found", "storeName": "Cart 54",
           "sourceFile": "counter_f9863df608be4571.jpg"}]
    day = dt.date(2026, 12, 9)
    ref = docs.analysis_ref(docs.input_ref("counter_f9863df608be4571.jpg", "a" * 64), "b" * 64)

    def store_image():
        return docs.persist_analysis(s3, T, ref=ref, store_key="cart_54", cart_id=54, store_name="Cart 54",
                                     entries=es, screenshots={1: b"jpg"}, analysed_at="2026-12-09T15:33:00+05:30",
                                     source={"key": "counter_f9863df608be4571.jpg", "etag": "e" * 32,
                                             "lastModified": ""}, day=day)
    r = store_image()
    vid = entries("clip.mp4", "2026-12-09", n=2, status="litter_detected")
    vid[0].update(litterClass="plastic_bag", confidenceScore=87.5, remark="=1 litter object: plastic_bag 87.5")
    docs.persist_analysis(s3, T, ref=docs.analysis_ref(docs.input_ref("clip.mp4", "c" * 64), "d" * 64),
                          store_key="cart_54", cart_id=54, store_name="", entries=vid,
                          source={"key": "clip.mp4", "etag": "", "lastModified": ""}, screenshots={1: b"a", 2: b"b"},
                          analysed_at="2026-12-09T15:40:00+05:30", day=day)
    text = s3.objs[r["individual_csv"]].decode()
    assert text.splitlines() == [
        "cart_id,camera_id,timestamp,image_name,litter_class,confidence_score,detection_status,remark",
        "54,,2026-12-09 15:32:06,counter_f9863df608be4571.jpg,,,clean,"
        "no litter detected by the model; pavement not found",
        "54,,2026-12-09 16:31:00,clip.mp4_s1.jpg,plastic_bag,87.5,litter_detected,"
        "'=1 litter object: plastic_bag 87.5",                          # spreadsheet-safe
        "54,,2026-12-09 16:32:00,clip.mp4_s2.jpg,,,litter_detected,litter_detected remark"]
    rows = docs.parse(text, r["individual_csv"])                    # read back losslessly
    got = {e["imageName"]: e for row in rows for e in row["entries"]}
    assert got["clip.mp4_s1.jpg"]["sourceFile"] == "clip.mp4" and got["clip.mp4_s1.jpg"]["remark"].startswith("=1")
    assert got["counter_f9863df608be4571.jpg"]["sourceFile"] == "counter_f9863df608be4571.jpg"
    assert {row["storeKey"] for row in rows} == {"cart_54"}
    snapshot = dict(s3.objs)
    assert store_image()["individual_existed"] and s3.objs == snapshot     # a retry rewrites nothing


def test_day_csv_of_the_11_column_format_is_converted_on_the_next_write():
    s3 = FakeS3()
    rows: list = []
    docs.merge_analysis(rows, store_key=STORE, cart_id=50, store_name="", entries=entries("a.mp4", "2026-12-01"),
                        source={"key": "a.mp4", "etag": "", "lastModified": ""}, now="2026-12-01T12:00:00+05:30")
    docs.put_once(s3, T, DAY_CSV, dc.to_csv(rows).encode(), "text/csv")
    persist(s3, "b.mp4", day="2026-12-01")
    text = s3.objs[DAY_CSV].decode()
    assert text.startswith(",".join(docs.DAY_COLUMNS)) and len(text.splitlines()) == 1 + 8
