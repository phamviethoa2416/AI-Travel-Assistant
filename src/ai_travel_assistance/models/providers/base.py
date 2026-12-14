from __future__ import annotations

import json
import math
import re
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, Field

from ai_travel_assistance.models.contracts import (
    ChatMessage,
    ToolSpec,
    ToolCallOut,
    Usage
)

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


class ProviderCall(BaseModel):
    model: str
    messages: list[ChatMessage]
    response_schema: dict[str, Any] | None = None
    schema_name: str = "result"
    tools: list[ToolSpec] = Field(default_factory=list)
    max_output_tokens: int = Field(default=1024, gt=0)
    temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)


class ProviderResult(BaseModel):
    content: str = ""
    tool_calls: list[ToolCallOut] = Field(default_factory=list)
    structured: Any | None = None
    usage: Usage = Field(default_factory=Usage)
    ttft_ms: float | None = Field(default=None, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    finish_reason: str | None = None


class EmbeddingResult(BaseModel):
    vectors: list[list[float]]
    usage: Usage = Field(default_factory=Usage)
    latency: float = Field(default=0.0, ge=0.0)


class ProviderError(RuntimeError):
    def __init__(
            self,
            message: str,
            *,
            retryable: bool = False,
            status: int | None = None,
            retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status
        self.retry_after = retry_after


@runtime_checkable
class ModelProvider(Protocol):
    async def generate(self, call: ProviderCall) -> ProviderResult: ...

    async def embedding(self, model: str, texts: list[str]) -> EmbeddingResult: ...

    async def aclose(self) -> None: ...


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    raw = value.strip()
    try:
        seconds = float(raw)
    except ValueError:
        seconds = None
    else:
        if not math.isfinite(seconds):
            return None
        return max(0.0, seconds)

    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return max(0.0, (dt - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError):
        return None


def raise_for_status(response: httpx.Response, body: str | None = None) -> None:
    if response.status_code < 400:
        return
    detail = (body or "")[:500]
    raise ProviderError(
        f"HTTP {response.status_code}: {detail}",
        retryable=response.status_code in RETRYABLE_STATUS,
        status=response.status_code,
        retry_after=parse_retry_after(response.headers.get("retry-after")),
    )


def parse_response(response: httpx.Response) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError as exc:
        raise ProviderError(
            f"Invalid JSON response body: {response.text[:200]}",
            retryable=True,
            status=response.status_code,
        ) from exc
    if not isinstance(data, dict):
        raise ProviderError(
            f"Expected JSON object from provider, got {type(data).__name__}",
            retryable=False,
            status=response.status_code,
        )
    return data


async def iter_sse(response: httpx.Response) -> AsyncIterator[tuple[str | None, str]]:
    event: str | None = None
    data: list[str] = []
    async for line in response.aiter_lines():
        if line == "":
            if data:
                yield event, "\n".join(data)
            event, data = None, []
            continue
        if line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if name == "event":
            event = value
        elif name == "data":
            data.append(value)
    if data:
        yield event, "\n".join(data)


def first_json_value(text: str) -> Any | None:
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char not in "{[":
            continue
        try:
            value, _end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        return value
    return None


def parse_json_lenient(text: str) -> Any | None:
    s = text.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except (json.JSONDecodeError, ValueError):
        pass
    match = _CODE_FENCE_RE.search(s)
    if match:
        inner = match.group(1).strip()
        try:
            return json.loads(inner)
        except (json.JSONDecodeError, ValueError):
            found = first_json_value(inner)
            if found is not None:
                return found
    return first_json_value(s)


def parse_json_object(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return None
    parsed = parse_json_lenient(value)
    return parsed if isinstance(parsed, dict) else None


class Stopwatch:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.first: float | None = None

    def mark_first(self) -> None:
        if self.first is None:
            self.first = time.perf_counter()

    @property
    def ttft_ms(self) -> float | None:
        return None if self.first is None else (self.first - self.t0) * 1000

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000
