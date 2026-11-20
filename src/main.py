import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from src.config import Config
from src.engines.registry import EngineRegistry
from src.exceptions import AppException, error_response, register_handlers
from src.ocr.config import OcrConfig
from src.ocr.limiter import OcrLimiter
from src.ocr.router import router as ocr_router
from src.ocr.service import OcrService

logger = logging.getLogger(__name__)
_SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}\Z")


def create_app(
    settings: Config | None = None,
    ocr_config: OcrConfig | None = None,
    engines: EngineRegistry | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Loaded per worker, never in a pre-fork module-level global.
        config = settings or Config()
        cfg = ocr_config or OcrConfig()
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        registry = engines or EngineRegistry()
        limiter = OcrLimiter(cfg)
        app.state.settings, app.state.ocr_config = config, cfg
        app.state.engines, app.state.limiter = registry, limiter
        app.state.ocr_service = OcrService(cfg, limiter)
        try:
            await run_in_threadpool(registry.load_all)
            yield
        finally:
            await limiter.drain()
            await run_in_threadpool(registry.close)

    # Read non-secret environment selection without requiring a service key at import.
    from dotenv import dotenv_values

    from src.config import PROJECT_ROOT

    environment = (
        settings.ENVIRONMENT
        if settings
        else os.getenv(
            "ENVIRONMENT",
            dotenv_values(PROJECT_ROOT / ".env").get("ENVIRONMENT") or "production",
        )
    )
    docs_enabled = environment in {"local", "staging"}
    app = FastAPI(
        title="OCR Service",
        version="1.0.0",
        lifespan=lifespan,
        openapi_url="/openapi.json" if docs_enabled else None,
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
    )
    register_handlers(app)

    @app.middleware("http")
    async def request_metadata(request: Request, call_next):
        started = time.perf_counter()
        supplied = request.headers.get("X-Request-Id", "")
        req_id = supplied if _SAFE_REQUEST_ID.fullmatch(supplied) else uuid.uuid4().hex
        request.state.request_id = req_id
        try:
            response = await call_next(request)
        except Exception:
            # Do not propagate backend exception text/tracebacks into Uvicorn logs.
            response = error_response(AppException())
        response.headers["X-Request-Id"] = req_id
        logger.info(
            "request id=%s status=%d duration_ms=%d",
            req_id,
            response.status_code,
            int((time.perf_counter() - started) * 1000),
        )
        return response

    app.include_router(ocr_router, prefix="/v1")

    @app.get("/health", tags=["Health"])
    async def health(request: Request):
        status = request.app.state.engines.status()
        ready = bool(status) and all(status.values())
        return JSONResponse(
            {"status": "ok" if ready else "degraded", "engines": status},
            status_code=200 if ready else 503,
        )

    return app


app = create_app()
