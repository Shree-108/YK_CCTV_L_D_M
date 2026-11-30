"""Cross-site write protection, independent of any login.

The API has no sign-in: anyone who can reach it (network-level access control, see deploy/nginx/yk-cctv.conf) may
use it. A web page on ANOTHER site, opened in the browser of such a person, could still make that browser send a
state-changing request (e.g. a form POST that uploads or deletes something) to the API. Browsers attach an ``Origin``
header to such requests, so a POST / PUT / PATCH / DELETE whose ``Origin`` is neither the API's own address (as seen
through Nginx's Host / X-Forwarded-Proto) nor one of ``CORS_ORIGINS`` is refused with 403. Requests without an
``Origin`` header (curl, scripts, server-to-server, the tests) and read-only methods are unaffected.

This is the same origin rule the API applied to browser writes before the login was removed. Pure ASGI, so uploads
and streams are not buffered.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Awaitable, Callable, Iterable
from urllib.parse import urlsplit

from starlette.requests import Request

log = logging.getLogger(__name__)

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def origin_allowed(request: Request, origin: str, allowed: Iterable[str]) -> bool:
    if origin == "null":
        return False
    o = urlsplit(origin)
    own = f"{request.url.scheme}://{request.url.netloc}"
    return f"{o.scheme}://{o.netloc}" in set(allowed) | {own}


class OriginCheckMiddleware:
    def __init__(self, app: Callable[..., Awaitable[None]], allowed_origins: Iterable[str] = ()) -> None:
        self.app = app
        self.allowed = tuple(allowed_origins)

    async def __call__(self, scope: dict[str, Any], receive: Callable, send: Callable) -> None:
        if scope["type"] == "http" and scope.get("method", "GET") not in SAFE_METHODS:
            request = Request(scope)
            origin = request.headers.get("origin")
            if origin is not None and not origin_allowed(request, origin, self.allowed):
                log.warning("origin check: %s %s from origin %r refused", scope.get("method"), scope.get("path"), origin)
                body = json.dumps({"detail": "Request origin not allowed"}).encode()
                await send({"type": "http.response.start", "status": 403,
                            "headers": [(b"content-type", b"application/json"),
                                        (b"content-length", str(len(body)).encode())]})
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)
