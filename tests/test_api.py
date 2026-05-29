from __future__ import annotations

import asyncio
import json
from typing import AsyncIterator

from fastapi.testclient import TestClient

from llm_ft.api import app


def test_health_ok() -> None:
    client = TestClient(app)
    r = client.get('/api/health')
    assert r.status_code == 200
    data = r.json()
    assert data.get('status') == 'ok'
    assert data.get('app') == 'llm-ft'
    assert isinstance(data.get('version'), str)
    assert isinstance(data.get('time'), str)


def test_chat_validation_error_for_empty_messages() -> None:
    client = TestClient(app)
    # Empty messages triggers Pydantic validation -> 400 via custom handler
    r = client.post('/api/chat', json={'messages': []})
    assert r.status_code == 400
    body = r.json()
    assert 'error' in body
    assert body['error']['message'] == 'Invalid request'


def test_chat_sse_connectivity(monkeypatch) -> None:
    client = TestClient(app)

    async def fake_stream_chat(_: dict) -> AsyncIterator[str]:
        # two small chunks, then a DONE marker, mirroring OpenAI-style SSE
        chunk1 = {
            'object': 'chat.completion.chunk',
            'choices': [{'delta': {'content': 'Hello'}, 'index': 0, 'finish_reason': None}],
        }
        chunk2 = {
            'object': 'chat.completion.chunk',
            'choices': [{'delta': {'content': ' world'}, 'index': 0, 'finish_reason': None}],
        }
        yield f"data: {json.dumps(chunk1)}\n\n"
        await asyncio.sleep(0)
        yield f"data: {json.dumps(chunk2)}\n\n"
        yield "data: [DONE]\n\n"

    # Patch the imported symbol used by the API module
    monkeypatch.setattr('llm_ft.api.stream_chat', fake_stream_chat, raising=True)

    # Use streaming request to iterate SSE lines
    with client.stream('POST', '/api/chat', json={
        'messages': [{'role': 'user', 'content': 'hi'}],
        'temperature': 0.1,
        'max_tokens': 8,
        'stream': True,
    }) as resp:
        assert resp.status_code == 200
        ctype = resp.headers.get('content-type', '')
        assert 'text/event-stream' in ctype

        text = ''.join(list(resp.iter_text()))
        # Basic shape checks
        assert 'data: ' in text
        assert 'Hello' in text and 'world' in text
        assert 'data: [DONE]' in text

