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


class _StreamStopFilter:
    """Incrementally strips stop markers from streamed text.

    This keeps a short tail buffer so markers such as ``<|im_start|>`` can be
    detected even when they arrive split across multiple SSE chunks.
    """

    def __init__(self, stop_sequences: List[str]):
        self.stop_sequences = [s for s in stop_sequences if s]
        self.pending = ""
        self.stopped = False
        self.tail_chars = max((len(s) for s in self.stop_sequences), default=0) - 1

    def push(self, text: str) -> tuple[str, bool]:
        if self.stopped or not text:
            return "", self.stopped

        self.pending += text
        stop_index = self._first_stop_index(self.pending)
        if stop_index is not None:
            emit = self.pending[:stop_index]
            self.pending = ""
            self.stopped = True
            return emit, True

        if self.tail_chars <= 0:
            emit = self.pending
            self.pending = ""
            return emit, False

        if len(self.pending) <= self.tail_chars:
            return "", False

        emit = self.pending[:-self.tail_chars]
        self.pending = self.pending[-self.tail_chars :]
        return emit, False

    def flush(self) -> str:
        if self.stopped:
            return ""
        emit = self.pending
        self.pending = ""
        return emit

    def _first_stop_index(self, text: str) -> Optional[int]:
        positions = [text.find(stop) for stop in self.stop_sequences]
        valid_positions = [pos for pos in positions if pos >= 0]
        if not valid_positions:
            return None
        return min(valid_positions)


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


def _prompt_format() -> str:
    """Return the prompt style used to talk to local backends.

    The reference project under /data/jsy/hmr/llmft trains and infers with a plain
    instruction format instead of a chat template, so we default to "instruction".
    """
    prompt_format = _env("INFERENCE_PROMPT_FORMAT", "instruction").strip().lower()
    if prompt_format not in {"instruction", "chat"}:
        return "instruction"
    return prompt_format


def _sampling_top_p() -> float:
    try:
        return float(_env("INFERENCE_TOP_P", "0.9"))
    except ValueError:
        return 0.9


def _default_stop_sequences() -> List[str]:
    base_stops = ["<|im_start|>", "<|im_end|>"]
    if _prompt_format() == "instruction":
        base_stops.extend([
            "### Instruction:",
            "### Input:",
            "### Response:",
        ])
    return base_stops


def _stop_sequences() -> List[str]:
    stops: List[str] = []
    for stop in _default_stop_sequences():
        if stop not in stops:
            stops.append(stop)

    stops_env = os.getenv("VLLM_STOP", "").strip()
    if not stops_env:
        return stops

    for stop in (x.strip() for x in stops_env.split(",")):
        if stop and stop not in stops:
            stops.append(stop)
    return stops


def _apply_vllm_sampling_controls(body: Dict[str, Any]) -> Dict[str, Any]:
    body["top_p"] = _sampling_top_p()

    stops = _stop_sequences()
    if stops:
        body["stop"] = stops

    try:
        freq_pen = os.getenv("OPENAI_FREQUENCY_PENALTY")
        pres_pen = os.getenv("OPENAI_PRESENCE_PENALTY")
        if freq_pen is not None and freq_pen != "":
            body["frequency_penalty"] = float(freq_pen)
        if pres_pen is not None and pres_pen != "":
            body["presence_penalty"] = float(pres_pen)
    except Exception:
        # Ignore malformed envs and proceed.
        pass

    return body


def _chunk_from_text(text: str) -> str:
    chunk = {
        "object": "chat.completion.chunk",
        "choices": [
            {
                "delta": {"content": text},
                "finish_reason": None,
                "index": 0,
            }
        ],
    }
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"


async def stream_chat(
    payload: ChatRequest,
) -> AsyncIterator[str]:
    """Stream chat tokens as SSE `data: ...` lines using the configured backend.

    Yields already-prefixed lines including trailing newlines. Final line is `data: [DONE]\n`.
    """
    backend = get_backend()
    sent_done = False
    try:
        if backend == "vllm":
            async for line in _stream_vllm(payload):
                if line.strip() == "data: [DONE]":
                    sent_done = True
                yield line
        else:
            async for line in _stream_llamacpp(payload):
                if line.strip() == "data: [DONE]":
                    sent_done = True
                yield line
    except asyncio.CancelledError:  # client disconnected
        return
    except Exception as e:  # noqa: BLE001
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
        if not sent_done:
            yield "data: [DONE]\n\n"


async def _stream_vllm(payload: ChatRequest) -> AsyncIterator[str]:
    if _prompt_format() == "chat":
        async for line in _stream_vllm_chat(payload):
            yield line
        return

    async for line in _stream_vllm_completion(payload):
        yield line


async def _stream_vllm_chat(payload: ChatRequest) -> AsyncIterator[str]:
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
    _apply_vllm_sampling_controls(body)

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
                if line.startswith("data: "):
                    yield line + "\n\n"
                else:
                    yield f"data: {line}\n\n"


async def _stream_vllm_completion(payload: ChatRequest) -> AsyncIterator[str]:
    host = _env("VLLM_HOST", "localhost")
    port = int(_env("VLLM_PORT", "8001"))
    url = f"http://{host}:{port}/v1/completions"

    body: Dict[str, Any] = {
        "model": _openai_model_name(),
        "prompt": _messages_to_prompt(payload.get("messages", [])),
        "temperature": payload.get("temperature", 0.7),
        "max_tokens": payload.get("max_tokens", 512),
        "stream": True,
    }
    stops = _stop_sequences()
    _apply_vllm_sampling_controls(body)
    stop_filter = _StreamStopFilter(stops)

    async with httpx.AsyncClient(timeout=None) as client:
        headers = {"Accept": "text/event-stream"}
        async with client.stream("POST", url, json=body, headers=headers) as r:
            r.raise_for_status()
            async for raw in r.aiter_lines():
                if raw is None:
                    continue
                line = raw.strip()
                if not line or not line.startswith("data:"):
                    continue

                data_str = line[len("data:") :].strip()
                if not data_str:
                    continue
                if data_str == "[DONE]":
                    tail = stop_filter.flush()
                    if tail:
                        yield _chunk_from_text(tail)
                    yield "data: [DONE]\n\n"
                    return

                try:
                    data = json.loads(data_str)
                except json.JSONDecodeError:
                    emit, should_stop = stop_filter.push(data_str)
                    if emit:
                        yield _chunk_from_text(emit)
                    if should_stop:
                        break
                    continue

                if not isinstance(data, dict):
                    continue

                choices = data.get("choices", [])
                if not choices or not isinstance(choices[0], dict):
                    continue

                text = choices[0].get("text") or ""
                finish_reason = choices[0].get("finish_reason")
                if text:
                    emit, should_stop = stop_filter.push(text)
                    if emit:
                        yield _chunk_from_text(emit)
                    if should_stop:
                        break
                if finish_reason is not None:
                    break

    tail = stop_filter.flush()
    if tail:
        yield _chunk_from_text(tail)


def _messages_to_chat_prompt(messages: List[ChatMessage]) -> str:
    """Convert chat messages into a simple prompt for completion backends."""
    parts: List[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = str(m.get("content", ""))
        if role == "system":
            parts.append(f"System: {content}\n")
        elif role == "assistant":
            parts.append(f"Assistant: {content}\n")
        else:
            parts.append(f"User: {content}\n")
    parts.append("Assistant: ")
    return "".join(parts)


def _messages_to_instruction_prompt(messages: List[ChatMessage]) -> str:
    """Build the instruction-style prompt used by /data/jsy/hmr/llmft."""
    normalized: List[ChatMessage] = []
    for message in messages:
        content = str(message.get("content", "")).strip()
        if not content:
            continue
        role = message.get("role", "user")
        if role not in {"system", "user", "assistant"}:
            role = "user"
        normalized.append({"role": role, "content": content})

    if not normalized:
        return "### Instruction:\n\n### Response:\n"

    last_user_idx: Optional[int] = None
    for idx in range(len(normalized) - 1, -1, -1):
        if normalized[idx].get("role") == "user":
            last_user_idx = idx
            break
    if last_user_idx is None:
        last_user_idx = len(normalized) - 1

    instruction = str(normalized[last_user_idx].get("content", "")).strip()
    input_parts: List[str] = []
    for idx, message in enumerate(normalized):
        if idx == last_user_idx:
            continue
        role = message.get("role", "user")
        content = str(message.get("content", "")).strip()
        if role == "system":
            label = "System"
        elif role == "assistant":
            label = "Assistant"
        else:
            label = "User"
        input_parts.append(f"{label}:\n{content}")

    if input_parts:
        context = "\n\n".join(input_parts)
        return (
            "### Instruction:\n"
            f"{instruction}\n\n"
            "### Input:\n"
            f"{context}\n\n"
            "### Response:\n"
        )

    return (
        "### Instruction:\n"
        f"{instruction}\n\n"
        "### Response:\n"
    )


def _messages_to_prompt(messages: List[ChatMessage]) -> str:
    if _prompt_format() == "chat":
        return _messages_to_chat_prompt(messages)
    return _messages_to_instruction_prompt(messages)


async def _stream_llamacpp(payload: ChatRequest) -> AsyncIterator[str]:
    host = _env("LLAMA_HOST", "localhost")
    port = int(_env("LLAMA_PORT", "8002"))
    url = f"http://{host}:{port}/completion"

    messages = payload.get("messages", [])
    prompt = _messages_to_prompt(messages)
    n_predict = payload.get("max_tokens", 512) or 512
    temperature = payload.get("temperature", 0.7) or 0.7
    stops = _stop_sequences()
    stop_filter = _StreamStopFilter(stops)

    body: Dict[str, Any] = {
        "prompt": prompt,
        "n_predict": int(n_predict),
        "temperature": float(temperature),
        "top_p": _sampling_top_p(),
        "stream": True,
    }
    if stops:
        body["stop"] = stops

    async with httpx.AsyncClient(timeout=None) as client:
        headers = {"Accept": "text/event-stream"}
        async with client.stream("POST", url, json=body, headers=headers) as r:
            r.raise_for_status()
            async for raw in r.aiter_lines():
                if raw is None:
                    continue
                line = raw.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:") :].strip()
                if data_str in {"", "[DONE]"}:
                    continue
                try:
                    data = json.loads(data_str)
                except Exception:
                    emit, should_stop = stop_filter.push(data_str)
                    if emit:
                        yield _chunk_from_text(emit)
                    if should_stop:
                        break
                    continue

                if isinstance(data, dict):
                    token = data.get("content") or data.get("token") or ""
                    stop = bool(data.get("stop")) if "stop" in data else False
                    if token:
                        emit, should_stop = stop_filter.push(token)
                        if emit:
                            yield _chunk_from_text(emit)
                        if should_stop:
                            break
                    if stop:
                        break

    tail = stop_filter.flush()
    if tail:
        yield _chunk_from_text(tail)
    yield "data: [DONE]\n\n"
