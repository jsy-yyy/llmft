from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .chat_backend import ChatRequest, get_backend, stream_chat
from .logging_utils import json_log, reset_request_id, set_request_id, since_ms
from .schemas import ChatRequestModel

app = FastAPI(title="llm-ft", version=__version__)


# Convert FastAPI's default 422 validation errors to HTTP 400 for client clarity.
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:  # noqa: D401
    return JSONResponse(
        status_code=400,
        content={
            "error": {
                "message": "Invalid request",
                "details": exc.errors(),
            }
        },
    )


@app.get("/api/health", response_class=JSONResponse)
def health() -> dict[str, str]:
    """Basic health check endpoint.

    Returns a minimal payload suitable for readiness probes.
    """
    return {
        "status": "ok",
        "app": "llm-ft",
        "version": __version__,
        "time": datetime.now(timezone.utc).isoformat(),
    }


CHAT_TIMEOUT_SEC = int(os.getenv("CHAT_TIMEOUT", "120"))


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """Attach a request id, measure latency, and emit a structured log.

    For streaming endpoints, this middleware logs the acceptance latency; the
    endpoint may emit a dedicated completion log when the stream ends.
    """
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex
    token = set_request_id(rid)
    request.state.request_id = rid
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        json_log(
            "http_error",
            level="ERROR",
            method=request.method,
            path=str(request.url.path),
            client_ip=request.client.host if request.client else None,
            error=str(exc),
        )
        reset_request_id(token)
        raise
    else:
        # Initial request log (for non-streaming, this is full latency)
        json_log(
            "http_request",
            level="INFO",
            method=request.method,
            path=str(request.url.path),
            status=response.status_code,
            latency_ms=since_ms(start),
            client_ip=request.client.host if request.client else None,
            ua=request.headers.get("user-agent"),
        )
        # Attach request id to the response for client correlation
        try:
            response.headers["X-Request-ID"] = rid
        except Exception:
            pass
        return response
    finally:
        reset_request_id(token)


@app.post("/api/chat")
async def chat(req: ChatRequestModel, request: Request) -> StreamingResponse:
    """OpenAI-style SSE chat endpoint.

    Accepts JSON body with fields: messages (list), temperature, max_tokens.
    Always streams response as text/event-stream with OpenAI-compatible chunks.
    """
    body: ChatRequest = req.model_dump()  # validated payload
    # Emit a start event with basic request metadata
    json_log(
        "chat_start",
        level="INFO",
        backend=get_backend(),
        n_messages=len(body.get("messages", []) or []),
        temperature=body.get("temperature"),
        max_tokens=body.get("max_tokens"),
    )

    async def _iter():
        backend_start = time.perf_counter()
        try:
            async with asyncio.timeout(CHAT_TIMEOUT_SEC):
                async for line in stream_chat(body):
                    # Ensure we flush promptly
                    yield line
            # Stream finished normally
            json_log(
                "chat_end",
                level="INFO",
                backend=get_backend(),
                backend_ms=since_ms(backend_start),
                status="ok",
            )
        except TimeoutError:
            # Emit an OpenAI-style error chunk then a DONE marker
            err = {
                "object": "chat.completion.chunk",
                "choices": [{"delta": {"content": ""}, "index": 0, "finish_reason": None}],
                "error": {"message": "request timeout"},
            }
            json_log(
                "chat_end",
                level="ERROR",
                backend=get_backend(),
                backend_ms=since_ms(backend_start),
                status="timeout",
            )
            yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:  # Best-effort error reporting
            json_log(
                "chat_end",
                level="ERROR",
                backend=get_backend(),
                backend_ms=since_ms(backend_start),
                status="error",
                error=str(exc),
            )
            err = {
                "object": "chat.completion.chunk",
                "choices": [{"delta": {"content": ""}, "index": 0, "finish_reason": None}],
                "error": {"message": "internal error"},
            }
            yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(_iter(), media_type="text/event-stream")


def _resolve_static_dir() -> Path:
    """Resolve the absolute path to the project-level static directory.

    This file lives under `src/llm_ft/`. The repository `static/` folder
    is located at the project root. We compute it relative to this file
    to avoid dependence on the working directory.
    """
    return Path(__file__).resolve().parent.parent.parent / "static"


# Mount static files at root path for the simple front-end placeholder.
static_dir = _resolve_static_dir()
app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
