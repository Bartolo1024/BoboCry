"""Local-only opt-in research inference, independent of default microphone model."""

import asyncio
import time
from fastapi import APIRouter, Request, HTTPException
from starlette.concurrency import run_in_threadpool
from app.explorer import local
from infant_cry.inference.research_registry import ResearchRegistry

router = APIRouter(prefix="/api/research")
registry = None
lock = asyncio.Semaphore(1)


def get_registry():
    global registry
    if registry is None:
        registry = ResearchRegistry()
    return registry


@router.get("/models")
def models(request: Request):
    local(request)
    return {"models": get_registry().list(), "default_model_unchanged": True}


@router.post("/predict")
async def predict(request: Request, model_id: str):
    local(request)
    body = bytearray()
    start = time.monotonic()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 10 * 1024 * 1024:
            raise HTTPException(413, "Upload exceeds 10 MB")
        body.extend(chunk)
    try:
        async with lock:

            def run():
                from infant_cry.inference.engine import InferenceEngine, InferenceConfig

                decoder = InferenceEngine(InferenceConfig())
                wave, sr = decoder.decode(bytes(body))
                return get_registry().predict(model_id, wave, sr)

            result = await run_in_threadpool(run)
        result["latency_ms"] = (time.monotonic() - start) * 1000
        return result
    except KeyError as e:
        raise HTTPException(404, str(e)) from None
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from None
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    finally:
        body.clear()
