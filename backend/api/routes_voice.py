"""Voice Analytics (/api/voice/*): CCTV audio -> transcripts -> product requests -> fulfilment -> weekly demand.

Thin, explicit forwarding to the separate VIMS service (backend/voice/client.py). Nothing here touches litter detection.
Access follows the rest of the API: no login; network-level restriction (deploy/nginx/yk-cctv.conf) plus the cross-site
write check (backend/api/origin_check.py). The VIMS API key is added server-side and never reaches the browser.

Every id that becomes part of a VIMS URL is validated (no path tricks), and only listed query parameters are passed on.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Literal, Optional

from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from backend.api.deps import get_state, safe_display_name, save_upload
from backend.services.state import AppState
from backend.voice.client import VoiceClient

router = APIRouter(prefix="/api/voice", tags=["voice analytics"])

AUDIO_VIDEO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".mp4", ".mkv", ".avi", ".mov", ".ts", ".webm"}
ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
Status = Literal["FULFILLED", "NOT_FULFILLED", "UNKNOWN"]


def get_voice(request: Request) -> VoiceClient:
    return request.app.state.voice_client


def _id(value: str, what: str) -> str:
    if not ID_RE.match(value):
        raise HTTPException(422, f"invalid {what}")
    return value


def _passthrough(r: Any) -> Response:
    keep = {k: v for k, v in r.headers.items()
            if k.lower() in ("content-disposition", "x-clip-start", "x-clip-end", "x-audio-variant")}
    return Response(r.content, status_code=r.status_code, media_type=r.headers.get("content-type"), headers=keep)


# ------------------------------------------------------------------------------------------------ status / upload
@router.get("/status")
def voice_status(request: Request, voice: VoiceClient = Depends(get_voice)) -> dict[str, Any]:
    """Is the voice service reachable? Always 200 (the UI shows a banner instead of failing)."""
    out = voice.status()
    out["default_store"] = request.app.state.app_state.cfg.voice_default_store
    return out


@router.post("/recordings", status_code=201)
async def upload_recording(request: Request, file: UploadFile = File(...),
                           store_id: str = Form(..., max_length=64), camera_id: Optional[str] = Form(None, max_length=40),
                           start_ts: Optional[str] = Form(None, max_length=40),
                           data_source: Optional[Literal["real", "synthetic_demo"]] = Form(None),
                           state: AppState = Depends(get_state),
                           voice: VoiceClient = Depends(get_voice)) -> dict[str, Any]:
    """Upload CCTV audio or video; VIMS extracts the audio track (FFmpeg) and queues the pipeline.

    The file is streamed to a temporary file (type and size checked), forwarded, then deleted: VIMS keeps the only
    copy, under its own retention policy. Uploading identical content again returns the existing analysis."""
    _id(store_id, "store_id")
    if camera_id:
        _id(camera_id, "camera_id")
    cfg = state.cfg
    tmp = await save_upload(file, AUDIO_VIDEO_EXTS, cfg.max_video_mb, cfg.voice_uploads_dir)
    try:
        status, body = await run_in_threadpool(
            voice.upload, tmp, safe_display_name(file.filename),
            {"store_id": store_id, "camera_id": camera_id, "start_ts": start_ts, "data_source": data_source})
    finally:
        tmp.unlink(missing_ok=True)
    body["duplicate"] = bool(body.get("duplicate")) or status == 200
    return body


# ------------------------------------------------------------------------------------------------ recordings
@router.get("/stores/{store_id}/recordings")
def list_recordings(store_id: str, camera_id: Optional[str] = None,
                    voice: VoiceClient = Depends(get_voice)) -> Any:
    return voice.get_json("/recordings", store_id=_id(store_id, "store_id"), camera_id=camera_id)


@router.get("/recordings/{recording_id}")
def get_recording(recording_id: str, voice: VoiceClient = Depends(get_voice)) -> Any:
    """Recording with per-stage jobs (status, errors) - polled by the UI for progress."""
    return voice.get_json(f"/recordings/{_id(recording_id, 'recording_id')}")


@router.get("/recordings/{recording_id}/conversations")
def get_conversations(recording_id: str, voice: VoiceClient = Depends(get_voice)) -> Any:
    """Timestamped speaker turns (S1, S2 ... per recording), roles, conversations, extractions and fulfilment."""
    return voice.get_json(f"/recordings/{_id(recording_id, 'recording_id')}/conversations")


@router.get("/recordings/{recording_id}/audio")
def get_audio(recording_id: str, start: float = Query(0.0, ge=0.0), end: Optional[float] = Query(None, gt=0.0),
              variant: Literal["original", "enhanced"] = "original",
              voice: VoiceClient = Depends(get_voice)) -> Response:
    """Evidence clip (WAV) for a time range; the original (not denoised) audio by default."""
    r = voice.request("GET", f"/recordings/{_id(recording_id, 'recording_id')}/audio",
                      params={"start": start, "end": end, "variant": variant})
    return _passthrough(r)


@router.post("/recordings/{recording_id}/process")
def process_recording(recording_id: str, body: dict[str, Any] = Body(default_factory=dict),
                      voice: VoiceClient = Depends(get_voice)) -> Any:
    """Retry / re-run (identical settings reuse finished stages; failed or cancelled stages run again)."""
    allowed = {k: body[k] for k in ("stages", "reverify") if k in body}
    return voice.request("POST", f"/recordings/{_id(recording_id, 'recording_id')}/process", json=allowed).json()


@router.post("/recordings/{recording_id}/cancel")
def cancel_recording(recording_id: str, voice: VoiceClient = Depends(get_voice)) -> Any:
    return voice.request("POST", f"/recordings/{_id(recording_id, 'recording_id')}/cancel").json()


# ------------------------------------------------------------------------------------------------ demand
@router.get("/stores/{store_id}/requests")
def list_requests(store_id: str, camera_id: Optional[str] = None, from_: Optional[date] = Query(None, alias="from"),
                  to: Optional[date] = None, status: Optional[Status] = None, product_key: Optional[str] = None,
                  recording_id: Optional[str] = None, page: int = Query(1, ge=1),
                  page_size: int = Query(50, ge=1, le=500), voice: VoiceClient = Depends(get_voice)) -> Any:
    """Customer product requests with FULFILLED / NOT_FULFILLED / UNKNOWN, confidence and evidence times."""
    return voice.get_json(f"/stores/{_id(store_id, 'store_id')}/requests", camera_id=camera_id, to=to,
                          status=status, product_key=product_key, recording_id=recording_id, page=page,
                          page_size=page_size, **{"from": from_})


@router.get("/stores/{store_id}/requests/export")
def export_requests(store_id: str, camera_id: Optional[str] = None,
                    from_: Optional[date] = Query(None, alias="from"), to: Optional[date] = None,
                    status: Optional[Status] = None, product_key: Optional[str] = None,
                    recording_id: Optional[str] = None, voice: VoiceClient = Depends(get_voice)) -> Response:
    """CSV of the analysed requests (UTF-8 with BOM: Hindi text opens correctly in Excel)."""
    r = voice.request("GET", f"/stores/{_id(store_id, 'store_id')}/requests/export",
                      params={"format": "csv", "camera_id": camera_id, "from": from_, "to": to, "status": status,
                              "product_key": product_key, "recording_id": recording_id})
    return _passthrough(r)


@router.get("/stores/{store_id}/analytics/weekly")
def weekly_analytics(store_id: str, camera_id: Optional[str] = None,
                     from_: Optional[date] = Query(None, alias="from"), to: Optional[date] = None,
                     granularity: Literal["day", "week"] = "week", voice: VoiceClient = Depends(get_voice)) -> Any:
    """Totals, status counts, per-day/week series, product x period frequency, high unfulfilled demand."""
    return voice.get_json(f"/stores/{_id(store_id, 'store_id')}/analytics/weekly", camera_id=camera_id, to=to,
                          granularity=granularity, **{"from": from_})


# ------------------------------------------------------------------------------------------------ notifications
@router.get("/stores/{store_id}/notifications")
def list_notifications(store_id: str, status: Optional[str] = Query(None, max_length=200),
                       type: Optional[str] = Query(None, max_length=400), severity: Optional[str] = None,
                       q: Optional[str] = Query(None, max_length=200), limit: int = Query(50, ge=1, le=500),
                       offset: int = Query(0, ge=0), voice: VoiceClient = Depends(get_voice)) -> Any:
    return voice.get_json("/notifications", store_id=_id(store_id, "store_id"), status=status, type=type,
                          severity=severity, q=q, limit=limit, offset=offset)


@router.get("/stores/{store_id}/notifications/counts")
def notification_counts(store_id: str, voice: VoiceClient = Depends(get_voice)) -> Any:
    return voice.get_json("/notifications/counts", store_id=_id(store_id, "store_id"))


@router.patch("/notifications/{notification_id}")
def update_notification(notification_id: str, body: dict[str, Any] = Body(...),
                        voice: VoiceClient = Depends(get_voice)) -> Any:
    """Mark read / acknowledged / reviewed / resolved / dismissed (with an optional note)."""
    payload = {k: body[k] for k in ("status", "note") if k in body}
    return voice.request("PATCH", f"/notifications/{_id(notification_id, 'notification_id')}", json=payload).json()
