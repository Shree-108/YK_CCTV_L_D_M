"""CCTV Litter Monitor - FastAPI backend.

Run from the project root:
    uvicorn backend.main:app --host 127.0.0.1 --port 8000

The API has no login, accounts or tokens. On a server, Nginx serves it at /ldm-api/ to loopback (SSH tunnel) and
private / VPN address ranges only (deploy/nginx/yk-cctv.conf); keep it off the public internet.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.origin_check import OriginCheckMiddleware
from backend.api.security_headers import DOCS_PATHS, SecurityHeadersMiddleware
from backend.api.routes import router
from backend.api.routes_lab import router as lab_router
from backend.api.routes_sampled import router as sampled_router
from backend.api.routes_results import router as results_router
from backend.api.routes_auto_roi import router as auto_roi_router
from backend.api.routes_voice import router as voice_router
from backend.core.config import AppConfig
from backend.voice.client import VoiceClient
from backend.services.state import AppState

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")


def create_app(cfg: Optional[AppConfig] = None, state: Optional[AppState] = None) -> FastAPI:
    cfg = cfg or AppConfig()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        st = state or AppState(cfg)
        app.state.app_state = st
        st.db.log_event("info", "system", "backend started",
                        data={"model": st.engine.version if st.engine else None})
        st.sync_cameras()
        # monitored region: load the segmenter + build missing camera ROIs in the background (never blocks start-up)
        import threading
        threading.Thread(target=st.warmup_roi, daemon=True, name="roi-warmup").start()
        yield
        st.shutdown()
        st.db.log_event("info", "system", "backend stopped")

    docs = cfg.enable_api_docs   # off by default: LM_ENABLE_API_DOCS=true turns /docs, /redoc, /openapi.json on
    app = FastAPI(title="CCTV Litter Monitor API", version="3.0.0", lifespan=lifespan,
                  docs_url="/docs" if docs else None, redoc_url="/redoc" if docs else None,
                  openapi_url="/openapi.json" if docs else None)
    # browser writes from another site are refused (independent of any login); innermost, so CORS still answers preflights
    app.add_middleware(OriginCheckMiddleware, allowed_origins=cfg.cors_origins)
    # only the explicit origins listed in CORS_ORIGINS (never "*"); no cookies or credentials are used
    app.add_middleware(CORSMiddleware, allow_origins=cfg.cors_origins, allow_methods=["*"],
                       allow_headers=["Content-Type"])
    # Content-Security-Policy + nosniff on every API response (the optional docs pages are exempt when enabled)
    app.add_middleware(SecurityHeadersMiddleware, exempt_prefixes=DOCS_PATHS if docs else ())
    app.include_router(lab_router)
    app.include_router(router)
    app.include_router(sampled_router)
    app.include_router(results_router)
    app.include_router(auto_roi_router)
    # Voice Analytics: forwards to the separate VIMS service (backend/voice/); independent of litter detection
    app.state.voice_client = VoiceClient(cfg)
    app.include_router(voice_router)
    # Plain API of the S3 service (backend/service/app.py): POST /api/v1/analyze with an s3_uri or an upload ->
    # analysis -> pictures + CSVs in S3; GET /api/v1/health; GET /api/v1/reports/complete.csv. Its model, S3 client and
    # worker load on the first /api/v1 request, so the rest of this app starts and runs as before.
    if cfg.s3_api:
        from backend.service.app import v1_router
        app.include_router(v1_router(links=False))
    return app


app = create_app()
