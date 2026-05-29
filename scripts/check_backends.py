from __future__ import annotations

import asyncio
import json
import os
from typing import Any, AsyncIterator, Dict, List, Literal, Optional

import httpx

Role = Literal["system", "user", "assistant"]


class ChatMessage(Dict[str, Any]):
    role: Role
    content: str


class ChatRequest(Dict[str, Any]):
    messages: List[ChatMessage]
    temperature: Optional[float]
    max_tokens: Optional[int]
    stream: Optional[bool]


def get_backend() -> str:
    """Return selected backend identifier.

    Defaults to 'vllm'. Accepts 'vllm' or 'llama_cpp'.
    """
    backend = os.getenv("MODEL_BACKEND", "vllm").strip().lower()
    if backend not in {"vllm", "llama_cpp"}:
        backend = "vllm"
    return backend


def _env(name: str, default: str) -> str:
    v = os.getenv(name)
    return v if v is not None and v != "" else default


def _openai_model_name() -> str:
    # Prefer explicit OPENAI_MODEL, then served model name for vLLM, else a placeholder.
    return _env("OPENAI_MODEL", _env("VLLM_MODEL_NAME", "local-model"))


async def stream_chat(
    payload: ChatRequest,
) -> AsyncIterator[str]:
    """Stream chat tokens as SSE `data: ...` lines using the configured backend.

    Yields already-prefixed lines including trailing newlines. Final line is `data: [DONE]\n`.
    """
    backend = get_backend()
    try:
        if backend == "vllm":
            async for line in _stream_vllm(payload):
                yield line
        else:
            async for line in _stream_llamacpp(payload):
                yield line
    except asyncio.CancelledError:  # client disconnected
        # Let the generator stop quietly
        return
    except Exception as e:  # noqa: BLE001
        # Emit a terminal error message in OpenAI-style event, then DONE
        err = {
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "delta": {"content": ""},
                    "finish_reason": None,
                    "index": 0,
                }
            ],
            "error": {"message": str(e)},
        }
        yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"
    finally:
        # Always send a DONE marker so clients can close cleanly
        yield "data: [DONE]\n\n"


async def _stream_vllm(payload: ChatRequest) -> AsyncIterator[str]:
    host = _env("VLLM_HOST", "localhost")
    port = int(_env("VLLM_PORT", "8001"))
    url = f"http://{host}:{port}/v1/chat/completions"
    body: Dict[str, Any] = {
        "model": _openai_model_name(),
        "messages": payload.get("messages", []),
        "temperature": payload.get("temperature", 0.7),
        "max_tokens": payload.get("max_tokens", 512),
        "stream": True,
    }

    # Optional decoding controls via env to help mitigate repetition/looping
    # STOP sequences: comma-separated strings (e.g., "<|eot_id|>,<|end_of_text|>")
    stops_env = os.getenv("VLLM_STOP", "").strip()
    if stops_env:
        stops = [s for s in (x.strip() for x in stops_env.split(",")) if s]
        if stops:
            body["stop"] = stops

    # OpenAI-compatible penalties if provided
    try:
        freq_pen = os.getenv("OPENAI_FREQUENCY_PENALTY")
        pres_pen = os.getenv("OPENAI_PRESENCE_PENALTY")
        if freq_pen is not None and freq_pen != "":
            body["frequency_penalty"] = float(freq_pen)
        if pres_pen is not None and pres_pen != "":
            body["presence_penalty"] = float(pres_pen)
    except Exception:
        # Ignore malformed envs and proceed
        pass

    async with httpx.AsyncClient(timeout=None) as client:
        headers = {"Accept": "text/event-stream"}
        async with client.stream("POST", url, json=body, headers=headers) as r:
            r.raise_for_status()
            async for raw in r.aiter_lines():
                if raw is None:
                    continue
                line = raw.strip()
                if not line:
                    continue
                # vLLM already uses OpenAI SSE format lines starting with 'data: '
                if line.startswith("data: "):
                    yield line + "\n\n"
                else:
                    # Normalize any bare JSON line to SSE data line
                    yield f"data: {line}\n\n"


def _messages_to_prompt(messages: List[ChatMessage]) -> str:
    """Convert chat messages into a simple prompt for llama.cpp /completion.

    This is a naive formatting; models with chat templates may require a system-specific template.
    """
    parts: List[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "system":
            parts.append(f"System: {content}\n")
        elif role == "assistant":
            parts.append(f"Assistant: {content}\n")
        else:
            parts.append(f"User: {content}\n")
    parts.append("Assistant: ")
    return "".join(parts)


async def _stream_llamacpp(payload: ChatRequest) -> AsyncIterator[str]:
    host = _env("LLAMA_HOST", "localhost")
    port = int(_env("LLAMA_PORT", "8002"))
    url = f"http://{host}:{port}/completion"

    messages = payload.get("messages", [])
    prompt = _messages_to_prompt(messages)
    n_predict = payload.get("max_tokens", 512) or 512
    temperature = payload.get("temperature", 0.7) or 0.7

    body = {
        "prompt": prompt,
        "n_predict": int(n_predict),
        "temperature": float(temperature),
        "stream": True,
    }

    async with httpx.AsyncClient(timeout=None) as client:
        headers = {"Accept": "text/event-stream"}
        async with client.stream("POST", url, json=body, headers=headers) as r:
            r.raise_for_status()
            async for raw in r.aiter_lines():
                if raw is None:
                    continue
                line = raw.strip()
                if not line:
                    continue
                if not line.startswith("data:"):
                    # Expect SSE lines; ignore anything else
                    continue
                data_str = line[len("data:") :].strip()
                if data_str in {"", "[DONE]"}:
                    continue
                try:
                    data = json.loads(data_str)
                except Exception:
                    # Treat as a plain token
                    chunk = {
                        "object": "chat.completion.chunk",
                        "choices": [
                            {"delta": {"content": data_str}, "index": 0, "finish_reason": None}
                        ],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    continue

                if isinstance(data, dict):
                    token = data.get("content") or data.get("token") or ""
                    stop = bool(data.get("stop")) if "stop" in data else False
                    if token:
                        chunk = {
                            "object": "chat.completion.chunk",
                            "choices": [
                                {
                                    "delta": {"content": token},
                                    "index": 0,
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    if stop:
                        break
