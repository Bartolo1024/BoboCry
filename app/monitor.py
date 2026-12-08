"""Home monitor API and LAN access control.

Requests from other devices (e.g. a phone on home Wi-Fi) must carry the monitor token as the
`X-Monitor-Token` header or `token` query parameter. Loopback clients are exempt. The token is
read from MONITOR_TOKEN (environment or .env), else generated once into data/monitor_token.
"""

import ipaddress
import json
import os
import secrets
from pathlib import Path
from urllib.parse import parse_qs
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from infant_cry.common import ROOT
from infant_cry.inference.home_recordings import EpisodeLabels

WEB = Path(__file__).parent
TOKEN_FILE = ROOT / "data/monitor_token"
PUBLIC_PREFIXES = ("/static/",)
PUBLIC_PATHS = {"/monitor", "/favicon.ico", "/health"}


def monitor_token():
    token = os.environ.get("MONITOR_TOKEN")
    if not token and (ROOT / ".env").exists():
        from dotenv import dotenv_values

        token = dotenv_values(ROOT / ".env", interpolate=False).get("MONITOR_TOKEN")
    if token:
        return token
    if TOKEN_FILE.exists():
        return TOKEN_FILE.read_text().strip()
    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(24)
    TOKEN_FILE.write_text(token)
    TOKEN_FILE.chmod(0o600)
    return token


def is_local(host):
    if host == "testclient":  # Starlette TestClient
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class LanAccessMiddleware:
    """Pure ASGI middleware covering HTTP and WebSocket requests."""

    def __init__(self, app, token=None):
        self.app = app
        self.token = token or monitor_token()

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        client = (scope.get("client") or ("",))[0]
        path = scope.get("path", "")
        if is_local(client) or path in PUBLIC_PATHS or path.startswith(PUBLIC_PREFIXES):
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers") or [])
        supplied = headers.get(b"x-monitor-token", b"").decode() or (
            parse_qs(scope.get("query_string", b"").decode()).get("token", [""])[0]
        )
        if supplied and secrets.compare_digest(supplied, self.token):
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps({"detail": "Monitor token required"}).encode()
        await send({"type": "http.response.start", "status": 401,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": body})


router = APIRouter()


def _service(request):
    service = getattr(request.app.state, "monitor", None)
    if service is None:
        from infant_cry.inference.home_monitor import MonitorService

        service = request.app.state.monitor = MonitorService()
    return service


@router.get("/monitor")
def monitor_page():
    return FileResponse(WEB / "templates/monitor.html")


@router.get("/api/monitor/state")
def monitor_state(request: Request):
    return _service(request).state()


@router.post("/api/monitor/start")
async def monitor_start(request: Request):
    service = _service(request)
    try:
        await run_in_threadpool(service.start)
    except (RuntimeError, ValueError, OSError) as e:
        raise HTTPException(503, str(e)) from None
    return service.state()


@router.post("/api/monitor/stop")
async def monitor_stop(request: Request):
    service = _service(request)
    await run_in_threadpool(service.stop)
    return service.state()


@router.get("/api/monitor/video.mjpg")
def monitor_video(request: Request):
    service = _service(request)
    if not service.running:
        raise HTTPException(409, "Monitor is not running")

    def stream():
        for frame in service.frames():
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")

    return StreamingResponse(stream(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


# ------------------------------------------------------------------------------- recordings
def _store(request):
    return _service(request).store


@router.get("/api/monitor/recordings")
def recordings(request: Request):
    from infant_cry.inference.home_recordings import LABEL_CHOICES

    return {"labels": list(LABEL_CHOICES), "recordings": _store(request).list()}


@router.get("/api/monitor/recordings/{episode_id}")
def recording(episode_id: str, request: Request):
    try:
        return _store(request).get(episode_id)
    except KeyError:
        raise HTTPException(404, "Recording not found") from None


@router.get("/api/monitor/recordings/{episode_id}/audio.wav")
def recording_audio(episode_id: str, request: Request):
    try:
        return FileResponse(_store(request).audio_path(episode_id), media_type="audio/wav",
                            headers={"Cache-Control": "no-store"})
    except KeyError:
        raise HTTPException(404, "Recording not found") from None


@router.put("/api/monitor/recordings/{episode_id}/labels")
def recording_labels(episode_id: str, labels: EpisodeLabels, request: Request):
    try:
        return _store(request).save_labels(episode_id, labels)
    except KeyError:
        raise HTTPException(404, "Recording not found") from None
    except ValueError as e:
        raise HTTPException(422, str(e)) from None


@router.delete("/api/monitor/recordings/{episode_id}")
def recording_delete(episode_id: str, request: Request):
    try:
        _store(request).delete(episode_id)
    except KeyError:
        raise HTTPException(404, "Recording not found") from None
    return {"deleted": episode_id}
