"""The application has no authentication (removed 2026-11-30): no login / account routes, no credentials needed for any
route, no auth settings. Access is limited at network level (deploy/nginx/yk-cctv.conf). The cross-site write check
(backend/api/origin_check.py) is kept: it does not depend on a login."""
from __future__ import annotations

from fastapi.testclient import TestClient

from backend.core.config import AppConfig
from backend.main import create_app


def test_no_auth_routes_or_settings(cfg):
    paths = create_app(cfg).openapi()["paths"]
    assert len(paths) > 50 and not [p for p in paths if p.startswith("/api/auth")]
    for name in ("admin_token", "auth_mode", "auth_db_path", "auth_idle_minutes"):
        assert not hasattr(AppConfig(), name)


def test_every_parameterless_get_route_works_without_credentials(cfg):
    app = create_app(cfg)
    skip = {"/api/stream", "/api/cameras/{cam_id}/stream"}            # endless streams
    with TestClient(app) as c:
        statuses = {p: c.get(p).status_code for p, ops in app.openapi()["paths"].items()
                    if "get" in ops and "{" not in p and p not in skip}
    assert len(statuses) > 20 and not {p: s for p, s in statuses.items() if s in (401, 403) or s >= 500}, statuses


def test_writes_work_without_credentials(cfg):
    with TestClient(create_app(cfg)) as c:
        assert c.post("/api/stores", json={"id": "S1", "name": "Store one"}).status_code == 201
        r = c.put("/api/settings", json={"tracking": {"temporal_window": 7, "min_confirmations": 4}})
        assert r.status_code == 200


def test_cross_site_browser_writes_are_refused(cfg):
    cfg.cors_origins = ["http://localhost:3010"]
    with TestClient(create_app(cfg)) as c:
        body = {"id": "S2", "name": "Store two"}
        assert c.post("/api/stores", json=body, headers={"Origin": "http://evil.example"}).status_code == 403
        assert c.post("/api/stores", json=body, headers={"Origin": "null"}).status_code == 403
        assert c.post("/api/stores", json=body, headers={"Origin": "http://localhost:3010"}).status_code == 201
        assert c.post("/api/stores", json={"id": "S3", "name": "x"},
                      headers={"Origin": "http://testserver"}).status_code == 201       # the API's own origin
        assert c.get("/api/stores", headers={"Origin": "http://evil.example"}).status_code == 200   # reads unaffected
