from __future__ import annotations

import json
import math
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
    RETRYABLE_STATUS, parse_json_object, response_object, response_list,
    response_text, token_count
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
        self._owns_client = client is None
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
            raise ProviderError(f"Network error: {type(exc).__name__}", retryable=True) from None
        raise_for_status(response)
        return self.from_completion(parse_response(response), call, sw)

    async def embedding(self, model: str, texts: list[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(vectors=[], usage=Usage(), usage_reported=True, latency_ms=0.0)
        sw = Stopwatch()
        try:
            response = await self.client.post(
                "embeddings",
                json={"model": model, "input": texts},
                headers=self.headers,
            )
        except httpx.HTTPError as exc:
            raise ProviderError(f"Network error: {type(exc).__name__}", retryable=True) from None
        raise_for_status(response)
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
            index = row.get("index")
            if type(index) is not int:
                raise ProviderError(
                    "Embedding response row has an invalid index",
                    retryable=False,
                )
            vector = row["embedding"]
            try:
                valid = bool(vector) and all(
                    type(item) in (int, float) and math.isfinite(item) for item in vector
                )
            except OverflowError:
                valid = False
            if not valid:
                raise ProviderError(
                    "Embedding response vector is empty or contains an invalid value",
                    retryable=False,
                )
            parsed.append((index, [float(item) for item in vector]))
        if len(parsed) != len(texts):
            raise ProviderError(
                "Embedding response count does not match input count",
                retryable=False,
            )
        parsed.sort(key=lambda item: item[0])
        if [index for index, _ in parsed] != list(range(len(texts))):
            raise ProviderError("Invalid embedding indices", retryable=False)
        if len({len(vector) for _, vector in parsed}) != 1:
            raise ProviderError("Inconsistent embedding dimensions", retryable=False)
        usage = response_object(data.get("usage") or {}, "usage")
        return EmbeddingResult(
            vectors=[vector for _index, vector in parsed],
            usage=Usage(input_tokens=token_count(usage.get("prompt_tokens"))),
            usage_reported=usage.get("prompt_tokens") is not None,
            latency_ms=sw.elapsed_ms,
        )

    async def aclose(self) -> None:
        if self._owns_client:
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
        choices = response_list(data.get("choices"), "choices")
        if not choices:
            raise ProviderError("Provider returned no completion choices", retryable=False)
        choice = response_object(choices[0], "choice")
        msg = response_object(choice.get("message"), "message")
        content = self.content_text(msg.get("content"))

        tool_calls = []
        for tc in response_list(msg.get("tool_calls") or [], "tool_calls"):
            tc = response_object(tc, "tool_call")
            func = response_object(tc.get("function"), "function")
            tool_calls.append(
                self.tool_call(
                    call_id=tc.get("id"),
                    name=func.get("name") or "",
                    arguments=func.get("arguments"),
                )
            )

        finish = choice.get("finish_reason")
        if finish is not None:
            finish = response_text(finish, "finish_reason")
        if tool_calls and finish in {"length", "content_filter"}:
            raise ProviderError("Incomplete tool call response", retryable=False)
        usage = response_object(data.get("usage") or {}, "usage")
        return ProviderResult(
            content=content,
            tool_calls=tool_calls,
            structured=parse_json_lenient(content) if call.response_schema is not None else None,
            usage=Usage(
                input_tokens=token_count(usage.get("prompt_tokens")),
                output_tokens=token_count(usage.get("completion_tokens")),
            ),
            usage_reported=all(usage.get(key) is not None for key in ("prompt_tokens", "completion_tokens")),
            latency_ms=sw.elapsed_ms,
            finish_reason=finish,
        )

    def tool_call(self, *, call_id: str | None, name: str, arguments: Any) -> ToolCallOut:
        parsed = parse_json_object(arguments)
        if parsed is None:
            raise ProviderError("Invalid tool call arguments", retryable=False)
        if not isinstance(name, str) or not name.strip():
            raise ProviderError("Invalid tool call name", retryable=False)
        if call_id is not None and not isinstance(call_id, str):
            raise ProviderError("Invalid tool call ID", retryable=False)
        raw = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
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
        raise ProviderError("Invalid completion content", retryable=False)

    async def generate_stream(self, call: ProviderCall, sw: Stopwatch) -> ProviderResult:
        content: list[str] = []
        tools: dict[int, dict[str, str | None]] = {}
        usage = Usage()
        usage_reported = False
        finish: str | None = None
        completed = False

        async with self.client.stream(
                "POST",
                "chat/completions",
                json=self.body(call, stream=True),
                headers=self.headers,
        ) as response:
            raise_for_status(response)
            async for _event, data in iter_sse(response):
                if data.strip() == "[DONE]":
                    completed = True
                    break
                try:
                    chunk = json.loads(data)
                except (ValueError, RecursionError):
                    raise ProviderError(
                        "Invalid SSE chunk", retryable=False
                    ) from None
                chunk = response_object(chunk, "SSE chunk")

                if chunk.get("error"):
                    err = chunk["error"]
                    code = err.get("code") if isinstance(err, dict) else None
                    retryable = (type(code) is int and code in RETRYABLE_STATUS) or (
                            isinstance(err, dict)
                            and err.get("type") in ("server_error", "rate_limit_error")
                    )
                    raise ProviderError("Provider returned a stream error", retryable=retryable)

                if chunk.get("usage"):
                    u = response_object(chunk["usage"], "usage")
                    usage = Usage(
                        input_tokens=token_count(u.get("prompt_tokens")),
                        output_tokens=token_count(u.get("completion_tokens")),
                    )
                    usage_reported = all(u.get(key) is not None for key in ("prompt_tokens", "completion_tokens"))

                for choice in response_list(chunk.get("choices") or [], "choices"):
                    choice = response_object(choice, "choice")
                    delta = response_object(choice.get("delta") or {}, "delta")
                    piece = self.content_text(delta.get("content"))
                    if piece:
                        sw.mark_first()
                        content.append(piece)
                    for pos, tc in enumerate(response_list(delta.get("tool_calls") or [], "tool_calls")):
                        tc = response_object(tc, "tool_call")
                        idx = tc.get("index")
                        if idx is not None and (type(idx) is not int or idx < 0):
                            raise ProviderError("Invalid tool call index", retryable=False)
                        slot_key = idx if idx is not None else pos
                        slot = tools.setdefault(
                            slot_key, {"id": None, "name": "", "arguments": ""}
                        )
                        if tc.get("id"):
                            slot["id"] = response_text(tc["id"], "tool_call.id")
                        fn = response_object(tc.get("function") or {}, "function")
                        fn_name = response_text(fn.get("name") or "", "function.name")
                        arguments = response_text(fn.get("arguments") or "", "function.arguments")
                        if fn_name or arguments:
                            sw.mark_first()
                        if fn_name and slot["name"] != fn_name:
                            slot["name"] = fn_name if not slot["name"] else f"{slot['name']}{fn_name}"
                        slot["arguments"] = (slot["arguments"] or "") + arguments
                    if choice.get("finish_reason"):
                        finish = response_text(choice["finish_reason"], "finish_reason")

            if not completed or finish is None:
                raise ProviderError("Incomplete streaming response", retryable=True)
            if tools and finish in {"length", "content_filter"}:
                raise ProviderError("Incomplete tool call response", retryable=False)

            text = "".join(content)
            return ProviderResult(
                content=text,
                tool_calls=[
                    self.tool_call(
                        call_id=v.get("id"),
                        name=v.get("name") or "",
                        arguments=v.get("arguments") or "",
                    )
                    for _, v in sorted(tools.items())
                ],
                structured=parse_json_lenient(text) if call.response_schema is not None else None,
                usage=usage,
                usage_reported=usage_reported,
                ttft_ms=sw.ttft_ms,
                latency_ms=sw.elapsed_ms,
                finish_reason=finish,
            )
