"""FastAPI application factory with async lifespan, request tracing middleware, and error handling."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from eu_energy_copilot import __version__
from eu_energy_copilot.agents.service import CopilotService
from eu_energy_copilot.api.routes import router
from eu_energy_copilot.bootstrap import build_runtime_components
from eu_energy_copilot.config import Settings, get_settings
from eu_energy_copilot.domain.exceptions import CopilotError

logger = logging.getLogger(__name__)


def create_app(
    *,
    settings: Settings | None = None,
    copilot_service: CopilotService | None = None,
) -> FastAPI:
    """Construct configured FastAPI app with clean lifespan management and RFC-style errors."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if copilot_service is not None:
            application.state.copilot_service = copilot_service
            yield
            return

        active_settings = settings or get_settings()
        components = build_runtime_components(active_settings, auto_bootstrap=True)
        ckpt_path = active_settings.checkpoint_db_path
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

        async with AsyncSqliteSaver.from_conn_string(str(ckpt_path)) as saver:
            application.state.copilot_service = CopilotService(
                settings=active_settings,
                llm=components.llm,
                retriever=components.retriever,
                duckdb_client=components.duckdb_client,
                trace_store=components.trace_store,
                checkpointer=saver,
            )
            try:
                yield
            finally:
                components.close()

    application = FastAPI(
        title="EU Energy Copilot API",
        description=(
            "Production-grade multi-agent RAG (Qdrant hybrid dense+BM25) + safe read-only "
            "DuckDB Text-to-SQL copilot for Spanish & European electricity regulation and Spot vs. PVPC analytics."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def request_context_middleware(request: Request, call_next: object) -> JSONResponse:
        req_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = req_id
        t0 = time.perf_counter()
        response: JSONResponse = await call_next(request)  # type: ignore[operator]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response

    @application.exception_handler(CopilotError)
    async def copilot_error_handler(request: Request, exc: CopilotError) -> JSONResponse:
        payload = exc.to_dict()
        payload["error"]["request_id"] = getattr(request.state, "request_id", None)
        return JSONResponse(status_code=exc.http_status, content=payload)

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request payload failed strict Pydantic v2 validation.",
                    "details": {"errors": exc.errors()},
                    "request_id": getattr(request.state, "request_id", None),
                }
            },
        )

    @application.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_server_error",
                    "message": "An unexpected internal error occurred.",
                    "details": {},
                    "request_id": getattr(request.state, "request_id", None),
                }
            },
        )

    application.include_router(router)
    return application


app = create_app()


def run_cli() -> None:
    """Console script entrypoint for `eu-energy-api`."""
    settings = get_settings()
    uvicorn.run(
        "eu_energy_copilot.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.app_env == "development",
    )
