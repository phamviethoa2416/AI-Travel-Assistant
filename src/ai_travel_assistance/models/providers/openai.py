from __future__ import annotations

import json
from typing import Any

import httpx

from ai_travel_assistance.models.contracts import Usage, ToolCallOut
from ai_travel_assistance.models.providers.base import (
    ProviderCall,
    ProviderResult,
    ProviderError,
    EmbeddingResult,
    Stopwatch,
    raise_for_status,
    parse_response,
    iter_sse,
    parse_json_lenient,
    RETRYABLE_STATUS, parse_json_object
)
from ai_travel_assistance.models.registry import ModelTarget


class OpenAIProvider:
    def __init__(
            self,
            target: ModelTarget,
            client: httpx.AsyncClient | None = None
    ):
        base_url = (target.base_url or "").strip().rstrip("/")
        if not base_url:
            raise ValueError(f"Target '{target.name}' requires a non-empty base_url")

        self.target = target
        self.headers = {"Content-Type": "application/json"}
        key = target.api_key()
        if key:
            self.headers["Authorization"] = f"Bearer {key}"

        expected_base = f"{base_url}/"
        if client is None:
            self.client = httpx.AsyncClient(
                base_url=expected_base,
                timeout=httpx.Timeout(target.timeout, connect=10.0),
            )
        else:
            actual = str(client.base_url).rstrip("/")
            if actual != base_url:
                raise ValueError(
                    f"Client base_url '{actual}' does not match target '{target.name}'"
                )
            self.client = client

    async def generate(self, call: ProviderCall) -> ProviderResult:
        stream = self.target.stream
        sw = Stopwatch()
        try:
            if stream:
                return await self.generate_stream(call, sw)
            response = await self.client.post(
                "chat/completions",
                json=self.body(call, stream=False),
                headers=self.headers,
            )
        except httpx.HTTPError as exc:
            raise ProviderError(f"Network error: {type(exc).__name__}: {exc}", retryable=True)
        raise_for_status(response, response.text)
        return self.from_completion(parse_response(response), call, sw)

    async def embedding(self, model: str, texts: list[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(vectors=[], usage=Usage(), latency=0.0)
        sw = Stopwatch()
        try:
            response = await self.client.post(
                "embeddings",
                json={"model": model, "input": texts},
                headers=self.headers,
            )
        except httpx.HTTPError as exc:
            raise ProviderError(f"Network error: {type(exc).__name__}: {exc}", retryable=True)
        raise_for_status(response, response.text)
        data = parse_response(response)
        rows = data.get("data") or []
        if not isinstance(rows, list):
            raise ProviderError("Embedding response data must be a list", retryable=False)
        parsed: list[tuple[int, list[float]]] = []
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("embedding"), list):
                raise ProviderError(
                    "Embedding response row is missing embedding",
                    retryable=False,
                )
            index = row.get("index", 0)
            if not isinstance(index, int):
                raise ProviderError(
                    "Embedding response row has an invalid index",
                    retryable=False,
                )
            vector = row["embedding"]
            if not all(isinstance(item, (int, float)) for item in vector):
                raise ProviderError(
                    "Embedding response vector contains a non-numeric value",
                    retryable=False,
                )
            parsed.append((index, [float(item) for item in vector]))
        if len(parsed) != len(texts):
            raise ProviderError(
                "Embedding response count does not match input count",
                retryable=False,
            )
        parsed.sort(key=lambda item: item[0])
        usage = data.get("usage") or {}
        return EmbeddingResult(
            vectors=[vector for _index, vector in parsed],
            usage=Usage(input_tokens=int(usage.get("prompt_tokens") or 0)),
            latency=sw.elapsed_ms / 1000,
        )

    async def aclose(self) -> None:
        await self.client.aclose()

    def body(self, call: ProviderCall, stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": call.model,
            "messages": [m.model_dump() for m in call.messages],
            self.target.max_tokens_param: call.max_output_tokens,
            "stream": stream,
        }
        if call.temperature is not None and self.target.supports_temperature:
            body["temperature"] = call.temperature
        if stream and getattr(self.target, "supports_stream_usage", True):
            body["stream_options"] = {"include_usage": True}
        if call.response_schema is not None:
            json_schema: dict[str, Any] = {
                "name": call.schema_name,
                "schema": call.response_schema,
            }
            if getattr(self.target, "strict_json_schema", True):
                json_schema["strict"] = True
            body["response_format"] = {"type": "json_schema", "json_schema": json_schema}
        if call.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in call.tools
            ]
            body["tool_choice"] = "auto"
        for key, value in self.target.extra_body.items():
            body.setdefault(key, value)
        return body

    def from_completion(
            self,
            data: dict[str, Any],
            call: ProviderCall,
            sw: Stopwatch,
    ) -> ProviderResult:
        choice = ((data.get("choices") or [{}])[0]) or {}
        msg = choice.get("message") or {}
        content = self.content_text(msg.get("content"))

        tool_calls = []
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            func = tc.get("function") or {}
            if not isinstance(func, dict):
                func = {}
            tool_calls.append(
                self.tool_call(
                    call_id=tc.get("id"),
                    name=func.get("name") or "",
                    arguments=func.get("arguments"),
                )
            )

        usage = data.get("usage") or {}
        return ProviderResult(
            content=content,
            tool_calls=tool_calls,
            structured=parse_json_lenient(content) if call.response_schema is not None else None,
            usage=Usage(
                input_tokens=int(usage.get("prompt_tokens") or 0),
                output_tokens=int(usage.get("completion_tokens") or 0),
            ),
            latency_ms=sw.elapsed_ms,
            finish_reason=choice.get("finish_reason"),
        )

    def tool_call(self, *, call_id: str | None, name: str, arguments: Any) -> ToolCallOut:
        if isinstance(arguments, dict):
            raw = json.dumps(arguments, ensure_ascii=False)
            parsed = arguments
        elif isinstance(arguments, str):
            raw = arguments
            parsed = parse_json_object(arguments) or {}
        else:
            raw = "" if arguments is None else str(arguments)
            parsed = {}
        return ToolCallOut(
            id=call_id,
            name=name,
            arguments=parsed,
            raw_arguments=raw,
        )

    def content_text(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            parts: list[str] = []
            for item in value:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "".join(parts)
        return str(value)

    async def generate_stream(self, call: ProviderCall, sw: Stopwatch) -> ProviderResult:
        content: list[str] = []
        tools: dict[int, dict[str, str | None]] = {}
        usage = Usage()
        finish: str | None = None

        async with self.client.stream(
                "POST",
                "chat/completions",
                json=self.body(call, stream=True),
                headers=self.headers,
        ) as response:
            if response.status_code >= 400:
                body = (await response.aread()).decode(errors="replace")
                raise_for_status(response, body)
            async for _event, data in iter_sse(response):
                if data.strip() == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise ProviderError(
                        f"Invalid SSE chunk: {data[:200]}", retryable=False
                    ) from exc

                if chunk.get("error"):
                    err = chunk["error"]
                    code = err.get("code") if isinstance(err, dict) else None
                    retryable = code in RETRYABLE_STATUS or (
                            isinstance(err, dict)
                            and err.get("type") in {"server_error", "rate_limit_error"}
                    )
                    raise ProviderError(f"Stream error: {err}", retryable=retryable)

                if chunk.get("usage"):
                    u = chunk["usage"]
                    usage = Usage(
                        input_tokens=int(u.get("prompt_tokens") or 0),
                        output_tokens=int(u.get("completion_tokens") or 0),
                    )

                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece = self.content_text(delta.get("content"))
                    if piece:
                        sw.mark_first()
                        content.append(piece)
                    for pos, tc in enumerate(delta.get("tool_calls") or []):
                        sw.mark_first()
                        idx = tc.get("index")
                        slot_key = idx if isinstance(idx, int) else pos
                        slot = tools.setdefault(
                            slot_key, {"id": None, "name": "", "arguments": ""}
                        )
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        fn_name = fn.get("name") or ""
                        if fn_name and slot["name"] != fn_name:
                            slot["name"] = fn_name if not slot["name"] else f"{slot['name']}{fn_name}"
                        slot["arguments"] = (slot["arguments"] or "") + (fn.get("arguments") or "")
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]

            text = "".join(content)
            return ProviderResult(
                content=text,
                tool_calls=[
                    self.tool_call(
                        name=v.get("name") or "",
                        arguments=v.get("arguments") or "",
                    )
                    for _, v in sorted(tools.items())
                ],
                structured=parse_json_lenient(text) if call.response_schema is not None else None,
                usage=usage,
                ttft_ms=sw.ttft_ms,
                latency_ms=sw.elapsed_ms,
                finish_reason=finish,
            )
