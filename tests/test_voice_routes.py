"""Voice Analytics routes (/api/voice/*) against a fake VIMS service (httpx.MockTransport).

What is checked here is LDM's side only: forwarding, the API key staying server-side, id/parameter whitelisting, upload
handling and error mapping. The voice pipeline itself is tested in the yatrikart-vims project.
"""
from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.voice.client import VoiceClient

KEY = "vims-secret-key-123"


class FakeVims:
    def __init__(self, up: bool = True) -> None:
        self.up = up
        self.calls: list[httpx.Request] = []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.calls.append(req)
        if not self.up:
            raise httpx.ConnectError("refused", request=req)
        if req.headers.get("x-api-key") != KEY:
            return httpx.Response(401, json={"detail": "invalid or missing API key"})
        p = req.url.path
        if p == "/health":
            return httpx.Response(200, json={"status": "ok", "version": "0.1.0",
                                             "capabilities": {"pyannote": False, "faster_whisper": True}})
        if p == "/stores":
            return httpx.Response(200, json=[{"store_id": "store_demo_001", "name": "Demo"}])
        if p == "/recordings" and req.method == "POST":
            body = req.content
            assert b'name="store_id"' in body and b"store_demo_001" in body
            return httpx.Response(201, json={"recording": {"recording_id": "rec_1"}, "jobs": [],
                                             "duplicate": False})
        if p == "/recordings/rec_1":
            return httpx.Response(200, json={"recording_id": "rec_1", "jobs": [{"stage": "asr", "status": "running"}]})
        if p == "/recordings/missing":
            return httpx.Response(404, json={"detail": "recording not found"})
        if p == "/recordings/rec_1/audio":
            return httpx.Response(200, content=b"RIFFfake", headers={"content-type": "audio/wav",
                                                                     "x-clip-start": "1.000", "x-other": "x"})
        if p == "/stores/store_demo_001/requests":
            return httpx.Response(200, json={"total": 1, "items": [{"fulfillment_status": "NOT_FULFILLED"}],
                                             "query": dict(req.url.params)})
        if p == "/stores/store_demo_001/requests/export":
            return httpx.Response(200, content="﻿request_id\nful_1\n".encode(),
                                  headers={"content-type": "text/csv",
                                           "content-disposition": 'attachment; filename="r.csv"'})
        if p == "/stores/store_demo_001/analytics/weekly":
            return httpx.Response(200, json={"totals": {"requests": 3}, "query": dict(req.url.params)})
        if p == "/notifications":
            return httpx.Response(200, json={"items": [], "query": dict(req.url.params)})
        if p.startswith("/notifications/") and req.method == "PATCH":
            return httpx.Response(200, json={"updated": json.loads(req.content)})
        if p == "/stores/boom/requests":
            return httpx.Response(500, json={"detail": "Traceback..."})
        return httpx.Response(404, json={"detail": f"no fake route {req.method} {p}"})


@pytest.fixture
def make_client(cfg):
    def _make(fake: FakeVims, key: str = KEY) -> TestClient:
        cfg.voice_api_key = key
        cfg.voice_api_url = "http://vims.test"
        app = create_app(cfg)
        app.state.voice_client = VoiceClient(cfg, transport=httpx.MockTransport(fake))
        return TestClient(app)
    return _make


def test_status_reports_service_and_never_fails(make_client):
    with make_client(FakeVims()) as c:
        s = c.get("/api/voice/status").json()
        assert s["available"] is True and s["stores"][0]["store_id"] == "store_demo_001"
        assert s["default_store"]
    with make_client(FakeVims(up=False)) as c:
        r = c.get("/api/voice/status")
        assert r.status_code == 200 and r.json()["available"] is False and "not reachable" in r.json()["message"]
    with make_client(FakeVims(), key="") as c:
        assert c.get("/api/voice/status").json()["configured"] is False


def test_api_key_is_added_server_side_and_never_returned(make_client):
    fake = FakeVims()
    with make_client(fake) as c:
        r = c.get("/api/voice/stores/store_demo_001/requests")
        assert r.status_code == 200
        assert KEY not in r.text and KEY not in c.get("/api/voice/status").text
    assert all(req.headers["x-api-key"] == KEY for req in fake.calls)


def test_only_listed_query_parameters_are_forwarded(make_client):
    with make_client(FakeVims()) as c:
        r = c.get("/api/voice/stores/store_demo_001/requests",
                  params={"status": "NOT_FULFILLED", "from": "2026-11-23", "evil": "1", "page_size": 10})
        q = r.json()["query"]
        assert q["status"] == "NOT_FULFILLED" and q["from"] == "2026-11-23" and "evil" not in q
        assert c.get("/api/voice/stores/store_demo_001/requests", params={"status": "MAYBE"}).status_code == 422
        w = c.get("/api/voice/stores/store_demo_001/analytics/weekly", params={"granularity": "day"}).json()
        assert w["query"]["granularity"] == "day"
        assert c.get("/api/voice/stores/store_demo_001/analytics/weekly",
                     params={"granularity": "month"}).status_code == 422


@pytest.mark.parametrize("bad", ["..%2Fstores", "a b", "x" * 65, "rec;drop"])
def test_ids_are_validated_before_building_upstream_urls(make_client, bad):
    fake = FakeVims()
    with make_client(fake) as c:
        assert c.get(f"/api/voice/recordings/{bad}").status_code in (404, 422)
    assert not [r for r in fake.calls if r.url.path not in ("/health", "/stores")]


def test_upload_is_forwarded_and_the_temporary_copy_deleted(make_client, cfg):
    with make_client(FakeVims()) as c:
        r = c.post("/api/voice/recordings", data={"store_id": "store_demo_001", "camera_id": "cam-1",
                                                  "data_source": "synthetic_demo"},
                   files={"file": ("clip.mp4", b"\x00" * 2048, "video/mp4")})
        assert r.status_code == 201 and r.json()["recording"]["recording_id"] == "rec_1"
        assert list(cfg.voice_uploads_dir.glob("*")) == []
        bad = c.post("/api/voice/recordings", data={"store_id": "store_demo_001"},
                     files={"file": ("notes.txt", b"hello", "text/plain")})
        assert bad.status_code == 415
        assert c.post("/api/voice/recordings", data={"store_id": "store_demo_001", "data_source": "fake"},
                      files={"file": ("clip.wav", b"\x00" * 10, "audio/wav")}).status_code == 422


def test_media_csv_and_notification_update(make_client):
    with make_client(FakeVims()) as c:
        a = c.get("/api/voice/recordings/rec_1/audio", params={"start": 1, "end": 3})
        assert a.status_code == 200 and a.headers["content-type"] == "audio/wav"
        assert a.headers["x-clip-start"] == "1.000" and "x-other" not in a.headers
        e = c.get("/api/voice/stores/store_demo_001/requests/export")
        assert e.headers["content-type"].startswith("text/csv") and "attachment" in e.headers["content-disposition"]
        n = c.patch("/api/voice/notifications/ntf_1", json={"status": "acknowledged", "note": "ok", "store_id": "x"})
        assert n.json() == {"updated": {"status": "acknowledged", "note": "ok"}}


def test_upstream_errors_are_mapped(make_client):
    with make_client(FakeVims()) as c:
        r = c.get("/api/voice/recordings/missing")
        assert r.status_code == 404 and r.json()["detail"] == "recording not found"
        assert c.get("/api/voice/stores/boom/requests").status_code == 502
    with make_client(FakeVims(up=False)) as c:
        r = c.get("/api/voice/recordings/rec_1")
        assert r.status_code == 503 and "not reachable" in r.json()["detail"]
    with make_client(FakeVims(), key="wrong") as c:
        r = c.get("/api/voice/recordings/rec_1")
        assert r.status_code == 503 and "API key" in r.json()["detail"]


def test_cross_site_writes_to_voice_routes_are_refused(make_client, cfg):
    cfg.cors_origins = ["http://localhost:3010"]
    with make_client(FakeVims()) as c:
        r = c.patch("/api/voice/notifications/ntf_1", json={"status": "read"},
                    headers={"Origin": "http://evil.example"})
        assert r.status_code == 403
