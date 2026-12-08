"""Local-only API. Microphone PCM stays in per-connection RAM."""

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import time
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from infant_cry.common import ROOT
from infant_cry.inference.engine import InferenceEngine, inference_config
from infant_cry.inference.streaming import RollingAudioBuffer
from infant_cry.inference.smoothing import PredictionSmoother

WEB = Path(__file__).parent


def create_app(config=None, engine_factory=InferenceEngine, monitor_autostart=None):
    cfg = config or inference_config()
    if monitor_autostart is None:
        from infant_cry.inference.home_monitor import service_config

        monitor_autostart = service_config().autostart

    @asynccontextmanager
    async def lifespan(app):
        app.state.engine = engine_factory(cfg)
        app.state.gate = asyncio.Semaphore(cfg.max_concurrent_inference)
        app.state.clients = 0
        app.state.monitor = None
        if monitor_autostart:
            from infant_cry.inference.home_monitor import MonitorService

            app.state.monitor = MonitorService()
            await run_in_threadpool(app.state.monitor.start)
        yield
        if app.state.monitor is not None:
            await run_in_threadpool(app.state.monitor.stop)
        app.state.engine = None

    app = FastAPI(title="Infant Cry AI — Research", lifespan=lifespan)
    from app.explorer import router as explorer_router

    app.include_router(explorer_router)
    from app.research_models import router as research_router

    app.include_router(research_router)
    from app.prediction_examples import router as examples_router

    app.include_router(examples_router)
    from app.monitor import LanAccessMiddleware, router as monitor_router

    app.include_router(monitor_router)
    app.add_middleware(LanAccessMiddleware)
    app.mount("/static", StaticFiles(directory=WEB / "static"), name="static")

    def check_origin(origin):
        if origin and origin not in cfg.allowed_origins:
            raise HTTPException(403, "Origin not allowed")

    @app.get("/")
    def home():
        return FileResponse(WEB / "templates/index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "model_ready": app.state.engine.ready, "mode": cfg.mode}

    @app.get("/api/models")
    def models():
        return app.state.engine.info()

    @app.get("/api/research")
    def research():
        # Aggregate-only metadata: never expose recording paths or infant IDs.
        summary = ROOT / "reports/unified_manifest.json"
        datasets = json.loads(summary.read_text()) if summary.exists() else {}
        runs = []
        for file in sorted((ROOT / "artifacts/experiments").glob("*/*/metrics.json")):
            m = json.loads(file.read_text())
            runs.append(
                {
                    "name": file.parent.parent.name,
                    "fold": file.parent.name,
                    "macro_f1": (m.get("validation") or {}).get("macro_f1"),
                    "training_seconds": m.get("training_seconds"),
                    "parameters": m.get("parameters"),
                    "smoke_test": "smoke" in file.parent.parent.name,
                }
            )
        registry = json.loads((ROOT / "configs/datasets.yaml").read_text())
        return {
            "datasets": datasets,
            "availability": [
                {"name": k, "status": v["status"], "license": v["license"]}
                for k, v in registry["datasets"].items()
            ],
            "experiments": runs,
            "inference": {
                "window_seconds": cfg.window_seconds,
                "hop_seconds": cfg.hop_seconds,
                "cry_threshold": cfg.cry_threshold,
                "reason_confidence_threshold": cfg.reason_confidence_threshold,
                "smoothing": cfg.smoothing.model_dump(),
                "min_consecutive_predictions": cfg.min_consecutive_predictions,
            },
        }

    @app.post("/api/predict")
    async def predict(request: Request):
        check_origin(request.headers.get("origin"))
        if not app.state.engine.ready:
            raise HTTPException(503, "Model unavailable; configure trained checkpoints")
        start = time.perf_counter()
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > cfg.max_upload_bytes:
                raise HTTPException(413, "File too large")
            body.extend(chunk)
        try:
            async with app.state.gate:

                def run():
                    y, sr = app.state.engine.decode(bytes(body))
                    return app.state.engine.predict(y, sr)

                result = await run_in_threadpool(run)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        finally:
            body.clear()
        result["server_end_to_end_latency_ms"] = (time.perf_counter() - start) * 1000
        return result

    @app.websocket("/ws/audio")
    async def audio(ws: WebSocket):
        origin = ws.headers.get("origin")
        if origin and origin not in cfg.allowed_origins:
            await ws.close(code=1008)
            return
        if app.state.clients >= cfg.max_connections:
            await ws.close(code=1013)
            return
        await ws.accept()
        app.state.clients += 1
        buffer = None
        smoother = PredictionSmoother(cfg)
        try:
            msg = await asyncio.wait_for(ws.receive_text(), timeout=10)
            if len(msg) > 2048:
                raise ValueError("Initialization message too large")
            init = json.loads(msg)
            if (
                init.get("type") != "init"
                or init.get("format") != "float32le"
                or init.get("channels") != 1
            ):
                raise ValueError("Expected mono float32le initialization")
            sr = init.get("sample_rate")
            if not isinstance(sr, int):
                raise ValueError("sample_rate must be an integer")
            buffer = RollingAudioBuffer(sr, cfg.window_seconds, cfg.hop_seconds)
            await ws.send_json(
                {
                    "type": "ready",
                    "sample_rate": sr,
                    "window_seconds": cfg.window_seconds,
                    "model_ready": app.state.engine.ready,
                }
            )
            while True:
                payload = await asyncio.wait_for(ws.receive_bytes(), timeout=30)
                if len(payload) > cfg.max_message_bytes:
                    raise ValueError("Audio message too large")
                tick = time.perf_counter()
                window = buffer.append(payload)
                if window is None:
                    await ws.send_json(
                        {
                            "type": "collecting",
                            "received_samples": buffer.received,
                            "buffer_samples": len(buffer.samples),
                        }
                    )
                    continue
                if not app.state.engine.ready:
                    await ws.send_json(
                        {
                            "type": "model_unavailable",
                            "message": "No trained checkpoint is loaded",
                            "received_samples": buffer.received,
                        }
                    )
                    continue
                async with app.state.gate:
                    result = await run_in_threadpool(app.state.engine.predict, window, sr)
                result = smoother.apply(result)
                result.update(
                    type="prediction",
                    received_samples=buffer.received,
                    buffer_samples=len(buffer.samples),
                    server_end_to_end_latency_ms=(time.perf_counter() - tick) * 1000,
                )
                await ws.send_json(result)
        except WebSocketDisconnect:
            pass
        except (ValueError, TypeError, KeyError, asyncio.TimeoutError):
            try:
                await ws.send_json(
                    {"type": "error", "message": "Invalid audio stream or connection timeout"}
                )
                await ws.close(code=1008)
            except RuntimeError:
                pass
        finally:
            if buffer:
                buffer.clear()
            smoother.reset()
            app.state.clients -= 1

    return app


app = create_app()
