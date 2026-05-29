from __future__ import annotations

import json
import sys
import time
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from typing import Any, Dict

# Correlation ID for logs; populated by middleware per-request
_request_id: ContextVar[str] = ContextVar("request_id", default="-")


def set_request_id(value: str) -> Token:
    """Set current request id in a contextvar and return the reset token."""
    return _request_id.set(value)


def reset_request_id(token: Token) -> None:
    """Reset the request id contextvar using the token returned by set()."""
    try:
        _request_id.reset(token)
    except Exception:
        # Defensive: never raise from logging cleanup
        pass


def get_request_id() -> str:
    """Return current request id or '-' if not set."""
    try:
        return _request_id.get()
    except LookupError:
        return "-"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _choose_stream(level: str):  # type: ignore[override]
    """INFO and below -> stdout; WARNING and above -> stderr."""
    upper = level.upper()
    if upper in {"ERROR", "CRITICAL"}:
        return sys.stderr
    return sys.stdout


def json_log(event: str, level: str = "INFO", **fields: Any) -> None:
    """Emit a structured JSON log line.

    Common fields:
    - ts: RFC3339 UTC timestamp
    - level: log level string
    - event: short event name (e.g., 'http_request', 'chat_start', 'chat_end')
    - request_id: correlation id if present
    Other keyword args are merged as top-level keys.
    """
    record: Dict[str, Any] = {
        "ts": _now_iso(),
        "level": level.upper(),
        "event": event,
        "request_id": get_request_id(),
    }
    record.update(fields)
    stream = _choose_stream(level)
    try:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
    except Exception:
        # Best-effort logging; never raise
        pass


def since_ms(start: float) -> int:
    """Return elapsed milliseconds since 'start' perf counter."""
    return int((time.perf_counter() - start) * 1000)
