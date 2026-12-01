"""User-facing 11-column store/day document download (backend/services/report_document.py) and
GET /api/detect/video/{job_id}/report?format=document."""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.database.db import Database
from backend.main import create_app
from backend.services import daily_csv as dc
from backend.services import garbage_export as ge
from backend.services import report_document as rd
from tests.test_daily_csv import CLASSES, HEADER, NVR, Env

FINISHED = "2026-11-24T05:30:00+00:00"          # = 2026-11-24T11:00:00+05:30


def finished(env: Env, job_id: str) -> dict:
    with env.db.connect() as c:
        c.execute("UPDATE sampled_jobs SET finished_at=? WHERE id=?", (FINISHED, job_id))
    return env.query("SELECT * FROM sampled_jobs WHERE id=?", (job_id,))[0]


def build(env: Env, job_id: str):
    return rd.build(env.query, env.settings, env.storage, finished(env, job_id), CLASSES)


def parse(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text, newline="")))


def test_exact_header_and_one_row_per_store_and_day(tmp_path):
    env = Env(tmp_path)
    rows, _ = build(env, env.job("sv_1"))
    text = rd.to_csv(rows)
    assert text.startswith(HEADER) and text.splitlines()[0].split(",") == rd.COLUMNS and len(rd.COLUMNS) == 11
    (r,) = parse(text)
    assert (r["storeKey"], r["cartId"], r["storeName"]) == ("TEST_STORE_01", "901", "TEST Store, Pune")
    assert r["date"] == "2026-11-19T00:00:00+05:30"
    entries, sources = json.loads(r["entries"]), json.loads(r["sourceFiles"])
    assert int(r["totalEntries"]) == len(entries) == 4
    assert [list(e) for e in entries] == [dc.ENTRY_FIELDS] * 4                     # importer-contract entry fields
    assert [e["detectionStatus"] for e in entries] == ["litter_detected", "clean", "view_blocked", "clean"]
    assert entries[0]["capturedAt"] == "2026-11-19T16:30:41+05:30"
    assert sources == [dc.source_file_info(NVR, tmp_path / "sv_1.mp4")]            # MD5 + file mtime of the video
    assert r["parserVersion"] == str(dc.PARSER_VERSION)


def test_entries_are_identical_to_the_daily_csv_contract(tmp_path):
    env = Env(tmp_path)
    jid = env.job("sv_1")
    _, expected, _ = dc.job_entries(env.query, env.settings, jid, CLASSES)
    rows, _ = build(env, jid)
    assert rows[0]["entries"] == expected


def test_synced_job_takes_the_stored_document_timestamps(tmp_path):
    env = Env(tmp_path)
    jid = env.job("sv_1")
    env.append(jid, now="2026-11-25T10:00:00+05:30")
    env.append(env.job("sv_2", filename="20261119_20261119090000_20261119090445_090000.mp4", video_bytes=b"v2"),
               now="2026-11-25T11:00:00+05:30")
    rows, missing = build(env, jid)
    (r,) = rows
    assert (r["createdAt"], r["updatedAt"], r["lastSyncedAt"]) == ("2026-11-25T10:00:00+05:30",
                                                                    "2026-11-25T11:00:00+05:30",
                                                                    "2026-11-25T11:00:00+05:30")
    assert len(r["entries"]) == 4 and [s["key"] for s in r["sourceFiles"]] == [NVR]   # only this analysis
    assert not any("lastSyncedAt" in m for m in missing)
    assert rd.validate(rows) == []


def test_unsynced_job_has_empty_last_synced_and_completion_time(tmp_path):
    env = Env(tmp_path)
    rows, missing = build(env, env.job("sv_1"))
    (r,) = rows
    assert r["lastSyncedAt"] == "" and r["createdAt"] == r["updatedAt"] == "2026-11-24T11:00:00+05:30"
    assert any(m.startswith("lastSyncedAt (2026-11-19)") for m in missing)
    assert rd.validate(rows) == []


def test_rescan_with_different_results_is_not_reported_as_synced(tmp_path):
    env = Env(tmp_path)
    env.append(env.job("sv_1"))                                                   # stored: litter in shot 1
    jid = env.job("sv_1_rescan", outcomes=("NO_LITTER", "NO_LITTER", "NO_LITTER", "NO_LITTER"))
    (r,), _ = build(env, jid)
    assert r["lastSyncedAt"] == "" and all(e["detectionStatus"] == "clean" for e in r["entries"])


def test_unregistered_store_is_empty_not_unassigned_and_reported(tmp_path):
    env = Env(tmp_path)
    rows, missing = build(env, env.job("sv_1", store=None, camera="CAM_UNKNOWN"))
    (r,) = rows
    assert (r["storeKey"], r["cartId"], r["storeName"]) == ("", "", "")
    assert any(m.startswith("storeKey/cartId/storeName") for m in missing)
    assert rd.validate(rows) == []


def test_recording_past_midnight_gives_one_row_per_day(tmp_path):
    env = Env(tmp_path)
    jid = env.job("sv_1", filename="clip.mp4", recording_start="2026-11-19T23:58:00+05:30")
    rows, _ = build(env, jid)
    assert [(r["date"], r["totalEntries"]) for r in rows] == [("2026-11-19T00:00:00+05:30", 2),
                                                             ("2026-11-20T00:00:00+05:30", 2)]
    assert all(e["capturedAt"][:10] == r["date"][:10] for r in rows for e in r["entries"])
    assert rd.validate(rows) == []


def test_missing_video_leaves_etag_empty_and_reports_it(tmp_path):
    env = Env(tmp_path)
    jid = env.job("sv_1")
    (tmp_path / "sv_1.mp4").unlink()
    (r,), missing = build(env, jid)
    assert r["sourceFiles"] == [{"key": NVR, "etag": "", "lastModified": ""}]
    assert any(m.startswith("sourceFiles") for m in missing)


def test_validation_blocks_broken_rows(tmp_path):
    env = Env(tmp_path)
    rows, _ = build(env, env.job("sv_1"))
    good = rows[0]
    assert rd.validate([]) != []
    assert any("totalEntries" in e for e in rd.validate([{**good, "totalEntries": 3}]))
    assert any("cartId" in e for e in rd.validate([{**good, "cartId": "901"}]))
    assert any("createdAt" in e for e in rd.validate([{**good, "createdAt": ""}]))
    assert any("date" in e for e in rd.validate([{**good, "date": "2026-11-19"}]))
    assert any("storeKey" in e for e in rd.validate([{**good, "storeKey": "REPLACE_WITH_S3_STORE_FOLDER"}]))
    assert any("twice" in e for e in rd.validate([good, dict(good)]))


# ------------------------------------------------------------------------------------------ API
@pytest.fixture
def app_client(cfg):
    with TestClient(create_app(cfg)) as c:
        yield c


def test_api_document_download(app_client, cfg):
    env = Env(Path(cfg.storage_dir))
    env.db = Database(cfg.db_path)
    env.query = ge.sqlite_query(env.db.path)
    jid = env.job("sv_20261124_105006_0e6287")
    finished(env, jid)
    base = f"/api/detect/video/{jid}/report"
    res = app_client.get(base, params={"format": "document"})
    assert res.status_code == 200, res.text
    assert res.headers["content-type"].startswith("text/csv")
    assert res.content.startswith(HEADER.encode()) and not res.content.startswith(b"\xef\xbb\xbf")
    (r,) = parse(res.content.decode("utf-8"))
    # app config: config/store_config.json default_store cart_50 (store name not known yet -> left empty)
    assert (r["storeKey"], r["cartId"], r["storeName"]) == ("cart_50", "50", "")
    assert r["date"] == "2026-11-19T00:00:00+05:30"
    assert "storeKey/cartId/storeName" not in res.headers.get("x-report-missing", "")
    assert int(r["totalEntries"]) == len(json.loads(r["entries"]))
    # existing formats are unchanged
    assert app_client.get(base, params={"format": "csv"}).content.startswith(b"timestamp,camera_id,")
    assert app_client.get(base).json()["total"] == 4


def test_api_document_without_recording_time_is_rejected(app_client, cfg):
    env = Env(Path(cfg.storage_dir))
    env.db = Database(cfg.db_path)
    env.query = ge.sqlite_query(env.db.path)
    jid = env.job("sv_20261124_105006_aaaaaa", filename="clip.mp4")             # no time in the name
    finished(env, jid)
    res = app_client.get(f"/api/detect/video/{jid}/report", params={"format": "document"})
    assert res.status_code == 422 and "recording time" in res.json()["detail"]


# ------------------------------------------------------------------------------------------ cumulative (Results)
V2 = "20261119_20261119170000_20261119170445_170000.mp4"
V3 = "20261119_20261119180000_20261119180445_180000.mp4"


def done_at(env: Env, job_id: str, when: str) -> str:
    with env.db.connect() as c:
        c.execute("UPDATE sampled_jobs SET finished_at=? WHERE id=?", (when, job_id))
    return job_id


def cumulative(env: Env):
    return rd.build_cumulative(env.query, env.settings, env.storage, CLASSES)


def test_cumulative_grows_by_four_per_new_video_and_matches_each_individual_download(tmp_path):
    env = Env(tmp_path)
    jobs = []
    for n, (name, data) in enumerate([(NVR, b"v1"), (V2, b"v2"), (V3, b"v3")], start=1):
        jobs.append(done_at(env, env.job(f"sv_{n}", filename=name, video_bytes=data), f"2026-11-24T0{n}:00:00+00:00"))
        rows, _, stats = cumulative(env)
        assert stats["entries"] == sum(r["totalEntries"] for r in rows) == 4 * n
        assert rd.validate(rows) == []
    (r,) = rows                                                        # one store, one recording day
    assert [s["key"] for s in r["sourceFiles"]] == [NVR, V2, V3]
    assert (r["createdAt"], r["updatedAt"]) == ("2026-11-24T06:30:00+05:30", "2026-11-24T08:30:00+05:30")
    for jid in jobs:                                                   # individual = exactly its own four entries
        (one,), _ = rd.build(env.query, env.settings, env.storage, env.query(
            "SELECT * FROM sampled_jobs WHERE id=?", (jid,))[0], CLASSES)
        assert one["totalEntries"] == 4 and all(e in r["entries"] for e in one["entries"])
        assert list(one) == list(r) == rd.COLUMNS


def test_cumulative_rescan_keeps_the_latest_analysis_once_and_reports_it(tmp_path):
    env = Env(tmp_path)
    done_at(env, env.job("sv_old"), "2026-11-24T01:00:00+00:00")
    done_at(env, env.job("sv_new", outcomes=("NO_LITTER",) * 4), "2026-11-24T02:00:00+00:00")
    (r,), missing, stats = cumulative(env)
    assert r["totalEntries"] == 4 and all(e["detectionStatus"] == "clean" for e in r["entries"])   # latest wins
    assert stats["superseded"] == 1 and any("replaced by the latest analysis" in m for m in missing)
    assert len({(e["sourceFile"], e["imageName"]) for e in r["entries"]}) == 4


def test_cumulative_is_read_only_and_repeatable(tmp_path):
    env = Env(tmp_path)
    env.job("sv_1")
    first = rd.to_csv(cumulative(env)[0])
    assert rd.to_csv(cumulative(env)[0]) == first                     # repeated exports: identical, no duplicates
    assert not (env.storage / "daily_csv").exists()                   # nothing written


def test_cumulative_reports_analyses_it_cannot_place(tmp_path):
    env = Env(tmp_path)
    env.job("sv_1")
    env.job("sv_notime", filename="clip.mp4")
    rows, missing, stats = cumulative(env)
    assert stats["entries"] == 4 and stats["no_time_screenshots"] == 4
    assert any(m.startswith("clip.mp4: 4 screenshot(s) of analysis sv_notime") for m in missing)


def test_cumulative_groups_by_store_and_recording_day(tmp_path):
    env = Env(tmp_path)
    for jid in (env.job("sv_a", filename=NVR, video_bytes=b"a"),
                env.job("sv_b", filename=V2, store="TEST_STORE_02", camera="CAM_B", video_bytes=b"b"),
                env.job("sv_c", filename="20261120_20261120090000_20261120090445_090000.mp4", video_bytes=b"c")):
        done_at(env, jid, FINISHED)
    rows, _, _ = cumulative(env)
    assert [(r["storeKey"], r["date"][:10], r["totalEntries"]) for r in rows] == [
        ("TEST_STORE_01", "2026-11-19", 4), ("TEST_STORE_02", "2026-11-19", 4), ("TEST_STORE_01", "2026-11-20", 4)]
    assert [r["cartId"] for r in rows] == [901, 902, 901]
    assert rd.validate(rows) == []


def test_cumulative_skips_unfinished_analyses(tmp_path):
    env = Env(tmp_path)
    env.job("sv_1")
    with env.db.connect() as c:
        c.execute("UPDATE sampled_jobs SET state='cancelled' WHERE id='sv_1'")
    rows, missing, stats = cumulative(env)
    assert rows == [] and stats["analyses"] == 0 and rd.validate(rows, allow_empty=True) == []


def test_api_cumulative_export_uses_the_same_header_and_counts(app_client, cfg):
    env = Env(Path(cfg.storage_dir))
    env.db = Database(cfg.db_path)
    env.query = ge.sqlite_query(env.db.path)
    empty = app_client.get("/api/results/document.csv")
    assert empty.status_code == 200 and empty.content == HEADER.encode() and empty.headers["x-report-entries"] == "0"
    a = finished(env, env.job("sv_20261124_105006_0e6287"))["id"]
    env.job("sv_20261124_105007_0e6288", filename=V2, video_bytes=b"v2")
    single = app_client.get(f"/api/detect/video/{a}/report", params={"format": "document"})
    res = app_client.get("/api/results/document.csv")
    assert res.status_code == 200, res.text
    assert res.content.splitlines()[0] == single.content.splitlines()[0] == HEADER.strip().encode()
    rows = parse(res.content.decode("utf-8"))
    assert re.fullmatch(r'attachment; filename="\d{4}_\d{2}_\d{2}_complete\.csv"', res.headers["content-disposition"])
    one = parse(single.content.decode("utf-8"))[0]["date"][:10].replace("-", "_")
    assert single.headers["content-disposition"] == f'attachment; filename="{one}.csv"'
    assert "content-disposition" in res.headers["access-control-expose-headers"].lower()
    assert sum(int(r["totalEntries"]) for r in rows) == 8 == int(res.headers["x-report-entries"])
    assert int(single.headers["x-report-entries"]) == 4
    assert all("sv_" not in r["entries"] for r in rows)                # no job ids in the report


def test_download_name_is_the_recording_day_only():
    rows = [{"date": "2026-11-06T00:00:00+05:30"}]
    assert rd.download_name(rows) == "2026_11_06.csv"
    rows.append({"date": "2026-11-19T00:00:00+05:30"})
    assert rd.download_name(rows) == "2026_11_19.csv"                     # several days: the latest
    assert re.fullmatch(r"\d{4}_\d{2}_\d{2}\.csv", rd.download_name([]))   # empty: today (India time)


def test_cumulative_download_name_is_the_export_day_in_india_time():
    utc = dt.timezone.utc
    assert rd.cumulative_download_name(dt.datetime(2026, 11, 30, 12, 0, tzinfo=utc)) == "2026_11_30_complete.csv"
    assert rd.cumulative_download_name(dt.datetime(2026, 11, 30, 19, 0, tzinfo=utc)) == "2026_12_01_complete.csv"
