from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Role = Literal['system', 'user', 'assistant']


class ChatMessageModel(BaseModel):
    role: Role
    content: str

    @field_validator('content')
    @classmethod
    def _non_empty_content(cls, v: str) -> str:
        v2 = v.strip()
        if not v2:
            raise ValueError('content must be non-empty')
        return v2


class ChatRequestModel(BaseModel):
    messages: list[ChatMessageModel] = Field(min_length=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=4096)
    # Client may send stream=false, but server always streams in this build
    stream: bool | None = True

