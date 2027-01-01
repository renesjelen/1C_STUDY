"""FastAPI: студия дообучения 1С × Swift-Qwen."""

from __future__ import annotations
from qwen_1c import __version__

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from urllib.parse import urlsplit
from fastapi.templating import Jinja2Templates

from qwen_1c.studio import jobs as jobs_mod
from qwen_1c.studio.paths import ROOT, ensure_dirs
from qwen_1c.studio import state as state_mod

HERE = Path(__file__).resolve().parent
TEMPLATES = Jinja2Templates(directory=str(HERE / "templates"))


def create_app() -> FastAPI:
    ensure_dirs()
    app = FastAPI(title="1C Study Studio", version=__version__)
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
            "index.html",
            {"title": "1C Study · Studio"},
        )

    @app.get("/api/overview")
    def api_overview():
        return state_mod.overview()

    @app.get("/api/config")
    def api_config_get():
        from qwen_1c.data.format_chat import resolve_system_prompt
        cfg = state_mod.load_config()
        return {
            "path": "configs/train_qlora.yaml",
            "data": cfg,
            "raw": state_mod.load_config_raw(),
            "system_prompt": resolve_system_prompt(cfg),
        }

    @app.put("/api/config")
    async def api_config_put(payload: dict[str, Any]):
        if "raw" in payload and payload["raw"] is not None:
            try:
                data = state_mod.save_config_raw(str(payload["raw"]))
            except Exception as exc:  # noqa: BLE001 — отдаём текст в UI
                raise HTTPException(400, str(exc)) from exc
            return {"ok": True, "data": data}
        if "data" not in payload or not isinstance(payload["data"], dict):
            raise HTTPException(400, "нужен data (object) или raw (string)")
        try: state_mod.save_config(payload["data"])
        except (ValueError,TypeError) as exc: raise HTTPException(400, str(exc)) from exc
        return {"ok": True, "data": state_mod.load_config()}

    @app.get("/api/jobs")
    def api_jobs():
        return {"jobs": jobs_mod.list_jobs()}

    @app.get("/api/jobs/{job_id}")
    def api_job(job_id: str):
        job = jobs_mod.get_job(job_id)
        if not job:
            raise HTTPException(404, "job not found")
        return job

    @app.get("/api/jobs/{job_id}/log")
    def api_job_log(job_id: str, tail: int = Query(250, ge=1, le=500)):
        if not jobs_mod.get_job(job_id):
            raise HTTPException(404, "job not found")
        return {"log": jobs_mod.read_log(job_id, tail=tail)}

    @app.post("/api/jobs/{kind}")
    async def api_start_job(kind: str, payload: dict[str, Any] | None = None):
        if kind not in {"prepare", "train", "export", "map"}:
            raise HTTPException(400, "kind: prepare|train|export|map")
        try:
            job = jobs_mod.start_job(kind, payload or {})  # type: ignore[arg-type]
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(400, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(500, str(exc)) from exc
        return job

    @app.post("/api/jobs/{job_id}/stop")
    def api_stop(job_id: str):
        try:
            return jobs_mod.stop_job(job_id)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/docs-file/{name}")
    def docs_file(name: str):
        allowed = {
            "BASE-MODEL.md": ROOT / "docs" / "BASE-MODEL.md",
            "DATASET.md": ROOT / "docs" / "DATASET.md",
            "PROJECT-MAP.md": ROOT / "docs" / "PROJECT-MAP.md",
        }
        path = allowed.get(name)
        if not path or not path.exists():
            raise HTTPException(404)
        return FileResponse(path, media_type="text/markdown; charset=utf-8")

    @app.get("/map")
    def map_html():
        path = ROOT / ".projectmap" / "out" / "map.html"
        if not path.exists():
            raise HTTPException(404, "Сначала соберите карту (кнопка «Обновить карту»)")
        return FileResponse(path)

    @app.get("/health")
    def health():
        return {"ok": True, "root": str(ROOT)}

    return app


app = create_app()
