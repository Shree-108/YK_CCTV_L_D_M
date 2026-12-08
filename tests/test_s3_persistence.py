"""S3 persistence of analysis outputs (backend/service/documents.py) against an in-memory fake S3.

Layout: {storeKey}/{MM-YYYY}/{DD-MM-YYYY}/litter-detection/img/{analysis_id}/... + .../csv/{analysis_id}/... +
.../litter-detection/csv/YYYY_MM_DD_complete.csv."""
from __future__ import annotations

import base64
import csv
import datetime as dt
import hashlib
import io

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


def complete_rows(s3, day: dt.date = DAY1, store: str = STORE):
    key = docs.complete_key(T, store, day)
    return docs.parse(s3.objs[key].decode(), key)


def total(s3, day: dt.date = DAY1, store: str = STORE) -> int:
    return sum(len(r["entries"]) for r in complete_rows(s3, day, store))


def test_layout():
    ref = docs.input_ref("NVR 1/20261119_x (2).mp4", "ab" * 32)
    assert ref == "20261119_x__2_abababababab"
    aid = docs.analysis_ref(ref, "cd" * 32)
    assert aid == ref + "_cdcdcdcdcd"
    f = docs.folder(T, STORE, aid, DAY1)
    assert f == f"svc_test/50/12-2026/01-12-2026/litter-detection/img/{aid}/"
    c = docs.csv_folder(f)
    assert c == f"svc_test/50/12-2026/01-12-2026/litter-detection/csv/{aid}/" and docs.img_of(c) == f
    assert docs.individual_key(c, "2026-11-19") == c + "2026_11_19.csv"
    assert docs.complete_key(T, STORE, DAY1) == ("svc_test/50/12-2026/01-12-2026/litter-detection/csv/"
                                                 "2026_12_01_complete.csv")
    for unresolved in ("", "cart_unassigned", "UNASSIGNED"):          # never filed under cart_unassigned
        with pytest.raises(docs.DocumentError, match="no store resolved"):
            docs.folder(T, unresolved, aid, DAY1)
    assert docs.parse_individual_key(T, c + "2026_11_19.csv") == {"store": "50", "ref": aid, "folder": f,
                                                                    "csv_folder": c}
    assert docs.parse_individual_key(T, f + "2026_11_19.csv") is None             # a CSV is only read from csv/
    # objects of the earlier per-day layout of the bucket are never mistaken for analysis CSVs
    assert docs.parse_individual_key(T, "svc_test/12-2026/01-12-2026/cart_unassigned/output_data/"
                                        "cart_unassigned_2026_12_01.csv") is None
    for bad in ("../x", "a/b", "litter-detection", "img", "csv"):
        with pytest.raises(docs.DocumentError):
            docs.folder(T, bad, aid, DAY1)


def test_each_analysis_gets_its_folder_and_complete_accumulates():
    s3 = FakeS3()
    folders = []
    for i, v in enumerate(("a.mp4", "b.mp4", "c.mp4", "d.mp4"), start=1):
        r = persist(s3, v)
        folders.append(r["folder"])
        assert r["folder"].startswith("svc_test/50/12-2026/01-12-2026/litter-detection/img/")
        keys = sorted(k for k in s3.objs if k.startswith(r["folder"]))
        assert keys == sorted([r["folder"] + f"screenshot_0{j}.jpg" for j in range(1, 5)])
        assert r["individual_csv"].startswith(r["csv_folder"]) and r["csv_folder"] == docs.csv_folder(r["folder"])
        ind = docs.parse(s3.objs[r["individual_csv"]].decode(), r["individual_csv"])
        assert len(ind) == 1 and len(ind[0]["entries"]) == 4 and ind[0]["sourceFiles"][0]["key"] == v
        assert ind[0]["storeKey"] == STORE and ind[0]["cartId"] == 50
        assert s3.objs[r["individual_csv"]].decode().startswith(HEADER + "\r\n")
        assert r["complete"]["key"] == ("svc_test/50/12-2026/01-12-2026/litter-detection/csv/"
                                        "2026_12_01_complete.csv")
        assert r["complete"]["totalEntries"] == 4 * i and total(s3) == 4 * i          # 4, 8, 12, 16
    assert len(set(folders)) == 4
    (row,) = complete_rows(s3)                                     # one store/day row, entries merged into it
    assert row["totalEntries"] == "16" and len(row["sourceFiles"]) == 4 and row["storeKey"] == STORE
    assert not [k for k in s3.objs if "cart_unassigned" in k]


def test_retry_is_idempotent_and_never_overwrites():
    s3 = FakeS3()
    first = persist(s3, "a.mp4")
    snapshot = dict(s3.objs)
    again = persist(s3, "a.mp4")                                    # retry / repeated submission, same results
    assert again["folder"] == first["folder"] and again["complete"]["written"] is False
    assert again["individual_existed"] and total(s3) == 4
    assert s3.objs == snapshot                                      # nothing added, nothing rewritten


def test_reanalysis_with_changed_results_never_collides_or_overwrites():
    """The reported failure: the same video analysed again with different pictures (e.g. after the ROI restoration)
    hit 'already exists with different content'. Now it gets its own folder; the earlier one stays intact and the
    complete CSV counts the input once, with the latest results."""
    s3 = FakeS3()
    first = persist(s3, "a.mp4", analysed_at="2026-12-01T10:00:00+05:30")
    snapshot = dict(s3.objs)
    second = persist(s3, "a.mp4", seed="with-roi", status="litter_detected", analysed_at="2026-12-01T11:00:00+05:30")
    assert second["folder"] != first["folder"]
    assert {k: s3.objs[k] for k in snapshot if not k.endswith("_complete.csv")} == \
        {k: v for k, v in snapshot.items() if not k.endswith("_complete.csv")}     # earlier outputs untouched
    assert second["complete"]["replaced"] == 4 and second["complete"]["added"] == 0
    (row,) = complete_rows(s3)
    assert len(row["entries"]) == 4 and {e["detectionStatus"] for e in row["entries"]} == {"litter_detected"}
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
    assert r["folder"] == f
    assert len([k for k in s3.objs if k.startswith(f)]) == 4 and r["complete"]["totalEntries"] == 4
    assert r["individual_csv"] in s3.objs
    r2 = persist(s3, "a.mp4")                                       # crashed after the complete CSV: no duplicate
    assert r2["complete"]["written"] is False and total(s3) == 4


def test_images_and_videos_accumulate_in_one_complete_csv():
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
        counts.append(r["complete"]["totalEntries"])
        assert len(docs.parse(s3.objs[r["individual_csv"]].decode(), "x")[0]["entries"]) == n
    assert counts == [1, 5, 6] and total(s3) == 6


def test_new_export_day_is_rebuilt_from_the_per_analysis_csvs(monkeypatch):
    s3 = FakeS3()
    persist(s3, "a.mp4")
    persist(s3, "b.mp4", day="2026-11-20")
    day2 = DAY1 + dt.timedelta(days=1)
    r = persist(s3, "c.mp4", processing=day2)
    assert r["folder"].startswith("svc_test/50/12-2026/02-12-2026/litter-detection/img/")
    assert r["complete"]["created_from"] == "per-analysis CSVs" and r["complete"]["totalEntries"] == 12
    assert r["complete"]["added"] == 4                              # its own entries are counted as added
    assert total(s3, DAY1) == 8 and total(s3, day2) == 12            # yesterday's file untouched
    monkeypatch.setattr(docs, "today", lambda: day2)
    name, text, n = docs.complete_text(s3, T)
    assert name == "2026_12_02_complete.csv" and n == 12
    got = list(csv.DictReader(io.StringIO(text, newline="")))
    assert [(r["date"][:10], r["totalEntries"]) for r in got] == [("2026-11-19", "8"), ("2026-11-20", "4")]


def test_unresolved_store_stores_nothing():
    s3 = FakeS3()
    with pytest.raises(docs.DocumentError, match="no store resolved"):
        persist(s3, "a.mp4", store="")
    assert s3.objs == {}


def test_new_day_carries_forward_records_without_a_per_analysis_csv():
    """Consolidated legacy records live only in the complete CSV; the next day's file must keep them."""
    s3 = FakeS3()
    persist(s3, "a.mp4")
    key = docs.complete_key(T, STORE, DAY1)
    rows = docs.parse(s3.objs[key].decode(), key)
    docs.merge_analysis(rows, store_key=STORE, cart_id=50, store_name="", entries=entries("legacy.mp4", "2026-10-29"),
                        source={"key": "legacy.mp4", "etag": "", "lastModified": ""}, now="2026-12-01T12:00:00+05:30")
    body = dc.to_csv(rows).encode()
    s3.put_object(Bucket="bucket", Key=key, Body=body, ContentType="text/csv",
                  ChecksumSHA256=base64.b64encode(hashlib.sha256(body).digest()).decode(), IfMatch=s3.etags[key])
    day2 = DAY1 + dt.timedelta(days=1)
    r = persist(s3, "b.mp4", processing=day2)
    assert r["complete"]["totalEntries"] == 12 and total(s3, day2) == 12          # 4 a + 4 legacy + 4 b
    assert {s["key"] for row in complete_rows(s3, day2) for s in row["sourceFiles"]} == {"a.mp4", "legacy.mp4", "b.mp4"}


def test_rebuild_applies_analyses_in_order_latest_wins():
    s3 = FakeS3()
    persist(s3, "a.mp4", analysed_at="2026-12-01T10:00:00+05:30")
    persist(s3, "a.mp4", seed="v2", status="litter_detected", analysed_at="2026-12-01T12:00:00+05:30")
    rows = docs.rebuild_rows(s3, T, store=STORE)
    (row,) = rows
    assert len(row["entries"]) == 4 and {e["detectionStatus"] for e in row["entries"]} == {"litter_detected"}


def test_complete_text_creates_todays_file_from_history(monkeypatch):
    s3 = FakeS3()
    persist(s3, "a.mp4")
    later = DAY1 + dt.timedelta(days=3)
    monkeypatch.setattr(docs, "today", lambda: later)
    name, _, n = docs.complete_text(s3, T)                           # first download of a new day: nothing lost
    assert name == "2026_12_04_complete.csv" and n == 4
    assert docs.complete_key(T, STORE, later) in s3.objs


def test_other_stores_keep_their_own_folders_and_complete_csvs():
    s3 = FakeS3()
    persist(s3, "a.mp4")
    r = persist(s3, "b.mp4", store="store_12")
    assert r["folder"].startswith("svc_test/store_12/") and total(s3) == 4 and total(s3, store="store_12") == 4


def test_concurrent_writer_is_never_overwritten():
    s3 = FakeS3()
    persist(s3, "a.mp4")
    real_put = s3.put_object
    raced = {"done": False}

    def racing_put(**kw):                    # another process merges b.mp4 into the complete CSV just before our write
        if kw["Key"].endswith("_complete.csv") and not raced["done"]:
            raced["done"] = True
            rs = docs.parse(s3.objs[kw["Key"]].decode(), kw["Key"])
            docs.merge_analysis(rs, store_key=STORE, cart_id=50, store_name="", entries=entries("b.mp4"),
                                source={"key": "b.mp4", "etag": "1" * 32, "lastModified": ""},
                                now="2026-12-01T10:00:01+05:30")
            body = dc.to_csv(rs).encode()
            real_put(Bucket="bucket", Key=kw["Key"], Body=body, ContentType="text/csv",
                     ChecksumSHA256=base64.b64encode(hashlib.sha256(body).digest()).decode(),
                     IfMatch=s3.etags[kw["Key"]])
        return real_put(**kw)

    s3.put_object = racing_put
    r = persist(s3, "c.mp4")
    (row,) = complete_rows(s3)
    assert {s["key"] for s in row["sourceFiles"]} == {"a.mp4", "b.mp4", "c.mp4"} and len(row["entries"]) == 12
    assert r["complete"]["attempts"] == 2


def test_malformed_complete_is_left_untouched():
    s3 = FakeS3()
    key = docs.complete_key(T, STORE, DAY1)
    s3.objs[key], s3.etags[key] = b"a,b\r\n1,2\r\n", '"x"'
    with pytest.raises(docs.DocumentError, match="different header"):
        persist(s3, "a.mp4")
    assert s3.objs[key] == b"a,b\r\n1,2\r\n"
    with pytest.raises(docs.DocumentError, match="outside the prefix"):
        docs.put_once(s3, T, "other/x.jpg", b"x", "image/jpeg")
