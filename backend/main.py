"""FastAPI entry point.

    GET  /          -> frontend (static files)
    GET  /health    -> liveness + loaded components
    WS   /ws        -> real-time media + event stream (see streaming/protocol.py)
    WS   /presence  -> held open by every open browser tab (used for auto-shutdown)

Run:  python run.py               (starts server, opens Chrome, stops when the tab closes)
      python -m backend.main      (plain server, keeps running)
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from backend.config import settings
from backend.ingestion.vad import SileroModel
from backend.intelligence import load_intelligence
from backend.streaming.websocket_manager import Session
from backend.vision.describer import build_describer

logging.basicConfig(
    level=settings.log_level.upper(),
    format="%(asctime)s.%(msecs)03d %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("backend")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the VAD model once per process; every session shares the ONNX session.
    app.state.vad_model = SileroModel(settings.vad.model_path)
    # One vision-model client per process (None when no API key is configured).
    app.state.describer = build_describer(settings.vision)
    # Phase 3: speech recognition, answer model and voice (first run downloads ~110 MB of models).
    app.state.intelligence = await asyncio.to_thread(load_intelligence, settings)
    app.state.active_sessions = 0
    app.state.open_pages = 0
    app.state.pages_changed = asyncio.Event()
    log.info("Silero VAD loaded from %s", settings.vad.model_path)
    watcher = asyncio.create_task(_auto_shutdown_watcher(app)) if settings.auto_shutdown else None
    yield
    if watcher:
        watcher.cancel()


async def _auto_shutdown_watcher(app: FastAPI) -> None:
    """Stop the server once no tab is open and no media session is active for the grace period."""
    seen_page = False
    while True:
        await app.state.pages_changed.wait()
        app.state.pages_changed.clear()
        if app.state.open_pages > 0 or app.state.active_sessions > 0:
            seen_page = True
            continue
        if not seen_page:
            continue
        try:
            # A reload reconnects within the grace period and cancels the shutdown.
            await asyncio.wait_for(app.state.pages_changed.wait(), timeout=settings.auto_shutdown_grace_s)
        except TimeoutError:
            if app.state.open_pages == 0 and app.state.active_sessions == 0:
                log.info("Last browser tab closed – shutting down.")
                server = getattr(app.state, "server", None)
                if server is not None:
                    server.should_exit = True
                return


app = FastAPI(title="Real-Time Multimodal Voice Agent", lifespan=lifespan)


@app.middleware("http")
async def no_stale_frontend(request, call_next):
    """Make the browser re-check the page files on every load (cheap 304 if unchanged), so an
    updated app.js / style.css is always used instead of an old cached copy."""
    response = await call_next(request)
    if request.method == "GET" and not request.url.path.startswith(("/health", "/ws", "/presence")):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "app": "real-time-voice-agent",
        "vad_loaded": hasattr(app.state, "vad_model"),
        "vision_model": getattr(getattr(app.state, "describer", None), "name", None),
        "asr": getattr(getattr(getattr(app.state, "intelligence", None), "asr", None), "name", None),
        "llm": getattr(getattr(getattr(app.state, "intelligence", None), "llm", None), "name", None),
        "tts": getattr(getattr(getattr(app.state, "intelligence", None), "tts", None), "name", None),
        "active_sessions": getattr(app.state, "active_sessions", 0),
        "open_pages": getattr(app.state, "open_pages", 0),
    }


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    session = Session(ws, app.state.vad_model, settings, app.state.describer, app.state.intelligence)
    app.state.active_sessions += 1
    app.state.pages_changed.set()
    try:
        await session.run()
    finally:
        app.state.active_sessions -= 1
        app.state.pages_changed.set()


@app.websocket("/presence")
async def presence_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    app.state.open_pages += 1
    app.state.pages_changed.set()
    try:
        while True:
            await ws.receive_text()  # client only sends keep-alives
    except WebSocketDisconnect:
        pass
    finally:
        app.state.open_pages -= 1
        app.state.pages_changed.set()


# Mounted last so /ws and /health take precedence.
app.mount("/", StaticFiles(directory=settings.frontend_dir, html=True), name="frontend")


def serve(host: str = settings.host, port: int = settings.port) -> None:
    config = uvicorn.Config(app, host=host, port=port, log_level=settings.log_level.lower())
    server = uvicorn.Server(config)
    app.state.server = server  # lets the auto-shutdown watcher stop it
    server.run()


if __name__ == "__main__":
    serve()
