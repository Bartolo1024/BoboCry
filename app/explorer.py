"""Local-only review routes; no arbitrary-path or remote-audio access."""

import io
import os
from functools import lru_cache
from urllib.parse import urlparse
import numpy as np
import soundfile as sf
from scipy.signal import stft
from fastapi import APIRouter, HTTPException, Request, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from infant_cry.research.explorer import Explorer
from infant_cry.preprocessing.audio import load_audio
from infant_cry.research.features import pitch_harmonic, PITCH_NAMES

router = APIRouter(prefix="/api/explorer")


@lru_cache(maxsize=1)
def catalog():
    return Explorer(
        os.environ.get("CRY_RESEARCH_MANIFEST"),
        os.environ.get("CRY_REVIEW_DB"),
        os.environ.get("CRY_DATA_ROOT"),
    )


def local(request):
    if request.url.hostname not in ("localhost", "127.0.0.1", "::1", "testserver"):
        raise HTTPException(403, "Local research only")
    origin = request.headers.get("origin")
    if origin and urlparse(origin).netloc != request.url.netloc:
        raise HTTPException(403, "Origin not allowed")
    if request.client and request.client.host not in ("127.0.0.1", "::1", "testclient"):
        raise HTTPException(403, "Local research only")


@router.get("/samples")
def samples(
    request: Request,
    dataset: str | None = None,
    label: str | None = None,
    status: str | None = None,
    conflicts_only: bool = False,
    offset: int = Query(0, ge=0),
    limit: int = Query(30, ge=1, le=100),
):
    local(request)
    return catalog().list(dataset, label, status, conflicts_only, offset, limit)


def detail_or_404(sample_id):
    try:
        return catalog().detail(sample_id)
    except KeyError:
        raise HTTPException(404, "Unknown or held-out recording") from None


@router.get("/sample/{sample_id}")
def detail(request: Request, sample_id: str):
    local(request)
    return detail_or_404(sample_id)


@router.get("/audio/{sample_id}")
def audio(request: Request, sample_id: str):
    local(request)
    detail_or_404(sample_id)
    try:
        path = catalog().audio_path(sample_id)
    except ValueError:
        raise HTTPException(403, "Invalid dataset path") from None
    if path.suffix.lower() in (".wav", ".mp3", ".ogg", ".flac"):
        return FileResponse(path, headers={"Cache-Control": "no-store"})
    y, sr = load_audio(path)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    return Response(buf.getvalue(), media_type="audio/wav", headers={"Cache-Control": "no-store"})


@router.get("/visualization/{sample_id}")
def visualization(request: Request, sample_id: str):
    local(request)
    detail_or_404(sample_id)
    try:
        path = catalog().audio_path(sample_id)
    except ValueError:
        raise HTTPException(403, "Invalid dataset path") from None
    y, sr = load_audio(path)
    if len(y) > sr * 300:
        raise HTTPException(413, "Recording exceeds inspection duration limit")
    waveform = np.array([np.max(np.abs(v)) if len(v) else 0 for v in np.array_split(y, 800)])
    frequencies, times, z = stft(y, sr, nperseg=512, noverlap=256)
    db = 20 * np.log10(np.maximum(np.abs(z), 1e-8))
    db = np.clip(db, -160, 0)
    return {
        "sample_rate": sr,
        "duration": len(y) / sr,
        "waveform": waveform.tolist(),
        "spectrogram": db[::2, :: max(1, db.shape[1] // 240)].tolist(),
        "spectrogram_range_db": [-160, 0],
        "acoustics": dict(zip(PITCH_NAMES, map(float, pitch_harmonic(y, sr)))),
    }


class Review(BaseModel):
    status: str
    notes: str = Field(default="", max_length=4000)
    expected_revision: int = Field(default=0, ge=0)


@router.post("/review/{sample_id}")
def review(request: Request, sample_id: str, body: Review):
    local(request)
    detail_or_404(sample_id)
    try:
        return catalog().store.append(sample_id, body.status, body.notes, body.expected_revision)
    except ValueError as e:
        raise HTTPException(409 if "changed" in str(e) else 422, str(e)) from None
