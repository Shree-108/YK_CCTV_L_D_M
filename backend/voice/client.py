"""HTTP client for the VIMS voice-analytics service.

VIMS runs as its own process (own database, own job worker, own ML dependencies) on loopback. This client is the only
place that knows its address and API key; the key is added here and never returned to the browser.

Errors are mapped to what the web UI needs:
- VIMS not reachable / not configured  -> 503 "Voice analytics service is not reachable"
- VIMS 4xx                             -> same status, VIMS's ``detail`` message
- VIMS 5xx                             -> 502 (an upstream failure, not an LDM bug)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import HTTPException

from backend.core.config import AppConfig

log = logging.getLogger(__name__)

UNREACHABLE = "Voice analytics service is not reachable. Start it (see docs/VOICE_ANALYTICS.md) and retry."


class VoiceClient:
    def __init__(self, cfg: AppConfig, transport: Optional[httpx.BaseTransport] = None) -> None:
        self.base = cfg.voice_api_url
        self.timeout = cfg.voice_timeout_s
        self._key = cfg.voice_api_key
        self._transport = transport  # tests inject httpx.MockTransport

    @property
    def configured(self) -> bool:
        return bool(self.base and self._key)

    def _client(self, timeout: Optional[float] = None) -> httpx.Client:
        return httpx.Client(base_url=self.base, timeout=timeout or self.timeout, transport=self._transport,
                            headers={"X-API-Key": self._key})

    def _check(self, r: httpx.Response) -> httpx.Response:
        if r.status_code < 400:
            return r
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text[:300]
        if r.status_code in (401, 503) and "API key" in str(detail):
            log.error("VIMS rejected the configured key (status %s); check VOICE_API_KEY", r.status_code)
            raise HTTPException(503, "Voice analytics service is not configured correctly (API key).")
        if r.status_code >= 500:
            log.warning("VIMS error %s: %s", r.status_code, str(detail)[:300])
            raise HTTPException(502, f"Voice analytics service error: {str(detail)[:200]}")
        raise HTTPException(r.status_code, detail)

    def request(self, method: str, path: str, *, params: Optional[dict[str, Any]] = None,
                json: Any = None, timeout: Optional[float] = None) -> httpx.Response:
        if not self.configured:
            raise HTTPException(503, "Voice analytics is not configured (VOICE_API_URL / VOICE_API_KEY).")
        clean = {k: v for k, v in (params or {}).items() if v is not None and v != ""}
        try:
            with self._client(timeout) as c:
                return self._check(c.request(method, path, params=clean, json=json))
        except httpx.HTTPError as exc:
            log.warning("VIMS %s %s failed: %s", method, path, type(exc).__name__)
            raise HTTPException(503, UNREACHABLE) from exc

    def get_json(self, path: str, **params: Any) -> Any:
        return self.request("GET", path, params=params).json()

    def upload(self, path: Path, filename: str, form: dict[str, Any]) -> tuple[int, Any]:
        """Forward a saved upload as multipart; returns (status, body). Long timeout: files can be large."""
        if not self.configured:
            raise HTTPException(503, "Voice analytics is not configured (VOICE_API_URL / VOICE_API_KEY).")
        data = {k: str(v) for k, v in form.items() if v is not None and v != ""}
        try:
            with self._client(timeout=max(self.timeout, 600)) as c, path.open("rb") as fh:
                r = self._check(c.post("/recordings", data=data, files={"file": (filename, fh)}))
                return r.status_code, r.json()
        except httpx.HTTPError as exc:
            log.warning("VIMS upload failed: %s", type(exc).__name__)
            raise HTTPException(503, UNREACHABLE) from exc

    def status(self) -> dict[str, Any]:
        """Never raises: the UI shows a clear banner when the service is down."""
        if not self.configured:
            return {"available": False, "configured": False, "stores": [],
                    "message": "Voice analytics is not configured (VOICE_API_URL / VOICE_API_KEY)."}
        try:
            with self._client(timeout=5) as c:
                health = c.get("/health").json()
                stores = self._check(c.get("/stores")).json()
            return {"available": True, "configured": True, "stores": stores,
                    "version": health.get("version"), "message": None}
        except (httpx.HTTPError, HTTPException, ValueError) as exc:
            msg = exc.detail if isinstance(exc, HTTPException) else UNREACHABLE
            return {"available": False, "configured": True, "stores": [], "message": msg}
