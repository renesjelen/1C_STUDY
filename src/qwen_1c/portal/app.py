"""FastAPI portal: stages + SSE + logs."""

from __future__ import annotations
from qwen_1c import __version__

import asyncio
import json
import queue
from pathlib import Path
from qwen_1c.safety import require_job_id
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from urllib.parse import urlsplit
from fastapi.templating import Jinja2Templates

from qwen_1c.portal import bus, runner
from qwen_1c.portal.paths import EVENTS_PATH, LOGS_DIR, ROOT, ensure_dirs
from qwen_1c.portal.stages import catalog, enrich_catalog, start_gate

HERE = Path(__file__).resolve().parent
TEMPLATES = Jinja2Templates(directory=str(HERE / "templates"))


def create_app() -> FastAPI:
    ensure_dirs()
    app = FastAPI(title="1C Study · Train Portal", version=__version__)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"])
    @app.middleware("http")
    async def local_origin(request, call_next):
        origin=request.headers.get("origin")
        if origin and (urlsplit(origin).scheme != request.url.scheme or urlsplit(origin).netloc != request.url.netloc):
            from fastapi.responses import JSONResponse
            return JSONResponse({"detail":"Foreign origin rejected"},status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response
    app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return TEMPLATES.TemplateResponse(
            request,
            "pipeline.html",
            {"title": "Пайплайн дообучения"},
        )

    @app.get("/map")
    def project_map():
        """HTML-карта из .projectmap export (.projectmap/out/map.html)."""
        primary = ROOT / ".projectmap" / "out" / "map.html"
        fallback = HERE / "static" / "projectmap.html"
        path = primary if primary.is_file() else fallback
        if not path.is_file():
            raise HTTPException(
                404,
                "Нет map.html — соберите: local MAP_PR_AI export (optional)",
            )
        return FileResponse(path, media_type="text/html; charset=utf-8")

    @app.get("/api/health")
    def health():
        return {"ok": True, "local_only": True}

    @app.get("/api/pipeline")
    def api_pipeline():
        state = bus.read_state()
        act = runner.active()
        merged = enrich_catalog(state=state, active=act)
        live = None
        try:
            from qwen_1c.portal.live import build_snapshot

            live = build_snapshot(run_id=state.get("run_id"), stage=state.get("current_stage"))
        except Exception:
            live = None
        return {
            "current_stage": state.get("current_stage"),
            "run_id": state.get("run_id"),
            "updated_at": state.get("updated_at"),
            "stages": merged,
            "active": act,
            "busy": bool(act and act.get("alive")),
            "live": live,
        }

    @app.get("/api/live")
    def api_live():
        """GPU + phase/step/loss — readable without raw logs."""
        try:
            from qwen_1c.portal.live import build_snapshot, write_snapshot

            snap = write_snapshot()
            return snap
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(500, str(exc)) from exc

    @app.get("/api/events")
    def api_events(limit: int = Query(200, ge=1, le=500)):
        return {"events": bus.recent_events(limit=limit)}

    @app.get("/api/logs/{run_id}")
    def api_log(run_id: str, tail: int = Query(400, ge=1, le=500)):
        try: require_job_id(run_id, portal=True)
        except ValueError: raise HTTPException(404, "log not found")
        path = LOGS_DIR / f"{run_id}.log"
        if not path.exists():
            raise HTTPException(404, "log not found")
        if path.is_symlink() or path.resolve().parent != LOGS_DIR.resolve(): raise HTTPException(404, "log not found")
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 256 * 1024))
            lines = f.read(256 * 1024).decode("utf-8", errors="replace").splitlines()
        return {"run_id": run_id, "log": "\n".join(lines[-tail:])}

    @app.post("/api/stages/{stage_id}/start")
    def api_start(stage_id: str, payload: dict[str, Any] | None = None):
        try:
            gate = start_gate(stage_id, state=bus.read_state(), active=runner.active())
            if not gate.get("can_start"):
                raise RuntimeError(gate.get("reason") or "старт запрещён")
            return runner.start(stage_id, payload or {})
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/stages/stop")
    def api_stop():
        return runner.stop()

    @app.get("/api/sse")
    async def api_sse():
        q: queue.Queue = queue.Queue(maxsize=200)

        def _on_event(ev: dict[str, Any]) -> None:
            try:
                q.put_nowait(ev)
            except queue.Full:
                pass

        unsub = bus.subscribe(_on_event)

        async def gen():
            try:
                # snapshot
                snap = {
                    "type": "snapshot",
                    "pipeline": {
                        "current_stage": bus.read_state().get("current_stage"),
                        "stages": catalog(),
                        "state": bus.read_state(),
                    },
                    "events": bus.recent_events(80),
                }
                yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"
                while True:
                    try:
                        ev = await asyncio.get_event_loop().run_in_executor(
                            None, lambda: q.get(timeout=15)
                        )
                        yield f"data: {json.dumps({'type': 'event', 'event': ev}, ensure_ascii=False)}\n\n"
                    except Exception:
                        # heartbeat + pipeline refresh
                        yield f"data: {json.dumps({'type': 'ping', 'pipeline': bus.read_state()}, ensure_ascii=False)}\n\n"
            finally:
                unsub()

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
