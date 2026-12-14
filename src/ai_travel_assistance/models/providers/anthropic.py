from __future__ import annotations

import json
from typing import Any

import httpx

from ai_travel_assistance.models.contracts import ToolCallOut, Usage
from ai_travel_assistance.models.providers.base import ProviderCall, ProviderResult, Stopwatch, raise_for_status, \
    parse_response, ProviderError, parse_json_lenient, EmbeddingResult, iter_sse
from ai_travel_assistance.models.registry import ModelTarget

ANTHROPIC_VERSION = "2023-06-01"


class AnthropicProvider:
    def __init__(self, target: ModelTarget, client: httpx.AsyncClient | None = None) -> None:
        base_url = (target.base_url or "").strip().rstrip("/")
        if not base_url:
            raise ValueError(f"Target {target.name} requires a non-empty base_url")
        api_key = target.api_key()
        if not api_key:
            raise ValueError(f"Target {target.name} requires a valid API key")

        self.target = target
        self.endpoint = "messages" if base_url.endswith("/v1") else "v1/messages"
        self.headers = {
            "content-type": "application/json",
            "anthropic-version": ANTHROPIC_VERSION,
            "x-api-key": api_key,
        }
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

    async def aclose(self) -> None:
        await self.client.aclose()

    async def generate(self, call: ProviderCall) -> ProviderResult:
        sw = Stopwatch()
        try:
            if self.target.stream:
                return await self.stream(call, sw)
            response = await self.client.post(
                self.endpoint,
                json=self.body(call),
                headers=self.headers,
            )
        except httpx.HTTPError as exc:
            raise ProviderError(f"Network errors: {type(exc).__name__}: {exc}", retryable=True)
        raise_for_status(response, response.text)

        texts: list[str] = []
        tool_calls: list[ToolCallOut] = []
        data = parse_response(response)

        blocks = data.get("content") or []
        if not isinstance(blocks, list):
            raise ProviderError("Anthropic response content must be a list", retryable=False)
        for block in blocks:
            if not isinstance(block, dict):
                raise ProviderError("Anthropic response block must be an object", retryable=False)
            if block.get("type") == "text":
                texts.append(block.get("text") or "")
            elif block.get("type") == "tool_use":
                args = block.get("input")
                if not isinstance(args, dict):
                    raise ProviderError(
                        "Anthropic tool input must be an object",
                        retryable=False,
                    )
                tool_calls.append(
                    ToolCallOut(
                        id=block.get("id"),
                        name=block.get("name") or "",
                        arguments=args,
                        raw_arguments=json.dumps(args, ensure_ascii=False),
                    )
                )

        usage = data.get("usage") or {}
        return self.result(call, "".join(texts), tool_calls, usage, sw, data.get("stop_reason"))

    async def embedding(self, model: str, texts: list[str]) -> EmbeddingResult:
        raise ProviderError("Anthropic does not provide embeddings via the messages API", retryable=False)

    def body(self, call: ProviderCall) -> dict[str, Any]:
        if call.response_schema is not None and call.tools:
            raise ValueError("Anthropic Provider does not support response schema and tools together")

        system = "\n\n".join(m.content for m in call.messages if m.role == "system")

        messages: list[dict[str, str]] = []
        for msg in call.messages:
            if msg.role == "system":
                continue
            if messages and messages[-1]["role"] == msg.role:
                messages[-1]["content"] += f"\n\n{msg.content}"
            else:
                messages.append({
                    "role": msg.role,
                    "content": msg.content,
                })

        if not messages:
            raise ValueError("Anthropic requests require at least one non-system message")
        if messages[0]["role"] != "user":
            messages.insert(0, {
                "role": "user",
                "content": "Continue."
            })

        body: dict[str, Any] = {
            "model": call.model,
            "max_tokens": call.max_output_tokens,
            "messages": messages,
            "stream": self.target.stream,
        }
        if call.temperature is not None and self.target.supports_temperature:
            body["temperature"] = min(call.temperature, 1.0)
        if system:
            body["system"] = system
        if call.response_schema is not None:
            body["tools"] = [
                {
                    "name": call.schema_name,
                    "description": "Return the result strictly matching this schema.",
                    "input_schema": call.response_schema,
                }
            ]
            body["tool_choice"] = {
                "type": "tool",
                "name": call.schema_name
            }
        elif call.tools:
            body["tools"] = [{
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
            }
                for t in call.tools
            ]
            body["tool_choice"] = {"type": "auto"}

        for key, value in self.target.extra_body.items():
            body.setdefault(key, value)

        return body

    async def stream(self, call: ProviderCall, sw: Stopwatch) -> ProviderResult:
        texts: list[str] = []
        blocks: dict[int, dict[str, str | None]] = {}
        next_index = 0
        last_index = 0
        input_tokens = 0
        output_tokens = 0
        finish: str | None = None

        async with self.client.stream(
                "POST",
                self.endpoint,
                json=self.body(call),
                headers=self.headers,
        ) as response:
            if response.status_code >= 400:
                raise_for_status(response, (await response.aread()).decode(errors="replace"))
            async for event, data in iter_sse(response):
                try:
                    payload = json.loads(data)
                    if not isinstance(payload, dict):
                        raise ProviderError(
                            f"Anthropic SSE payload must be an object: {data[:200]}",
                            retryable=False,
                        )
                except json.JSONDecodeError as exc:
                    raise ProviderError(
                        f"Invalid SSE event payload: {data[:200]}", retryable=False
                    ) from exc

                kind = event or payload.get("type")
                if kind == "message_start":
                    u = (payload.get("message") or {}).get("usage") or {}
                    input_tokens = int(u.get("input_tokens") or input_tokens)
                    output_tokens = int(u.get("output_tokens") or output_tokens)
                elif kind == "content_block_start":
                    block = payload.get("content_block") or {}
                    index = payload.get("index")
                    if not isinstance(index, int) or isinstance(index, bool):
                        index = next_index
                    next_index = max(next_index, index + 1)
                    last_index = index
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        blocks[index] = {
                            "id": block.get("id"),
                            "name": block.get("name") or "",
                            "json": "",
                        }
                elif kind == "content_block_delta":
                    delta = payload.get("delta") or {}
                    sw.mark_first()
                    if delta.get("type") == "text_delta":
                        texts.append(delta.get("text") or "")
                    elif delta.get("type") == "input_json_delta":
                        idx = payload.get("index")
                        if not isinstance(idx, int) or isinstance(idx, bool):
                            idx = last_index
                        slot = blocks.setdefault(idx, {"id": None, "name": "", "json": ""})
                        slot["json"] = (slot["json"] or "") + (delta.get("partial_json") or "")
                elif kind == "message_delta":
                    u = payload.get("usage") or {}
                    if u.get("input_tokens"):
                        input_tokens = int(u["input_tokens"])
                    if u.get("output_tokens") is not None:
                        output_tokens = int(u["output_tokens"])
                    finish = (payload.get("delta") or {}).get("stop_reason") or finish
                elif kind == "error":
                    err = payload.get("error") or {}
                    retry = err.get("type") in {"overloaded_error", "api_error", "rate_limit_error"}
                    raise ProviderError(f"Anthropic stream error: {err}", retryable=retry)

        tool_calls: list[ToolCallOut] = []
        for _, b in sorted(blocks.items()):
            raw = b["json"] or ""
            parsed = parse_json_lenient(raw) if raw else {}
            tool_calls.append(
                ToolCallOut(
                    id=b["id"],
                    name=b["name"] or "",
                    arguments=parsed if isinstance(parsed, dict) else {},
                    raw_arguments=raw,
                )
            )
        usage = {"input_tokens": input_tokens, "output_tokens": output_tokens}
        return self.result(call, "".join(texts), tool_calls, usage, sw, finish)

    def result(
            self,
            call: ProviderCall,
            text: str,
            tool_calls: list[ToolCallOut],
            usage: dict[str, Any],
            sw: Stopwatch,
            finish: str | None,
    ) -> ProviderResult:
        structured: Any | None = None
        if call.response_schema is not None:
            forced = [tc for tc in tool_calls if tc.name == call.schema_name]
            if forced:
                if forced[0].raw_arguments:
                    parsed = parse_json_lenient(forced[0].raw_arguments)
                    structured = parsed if isinstance(parsed, dict) else None
                else:
                    structured = forced[0].arguments
            else:
                structured = parse_json_lenient(text)
            tool_calls = [tc for tc in tool_calls if tc.name != call.schema_name]
            text = text or (json.dumps(structured, ensure_ascii=False) if structured is not None else "")

        return ProviderResult(
            content=text,
            tool_calls=tool_calls,
            structured=structured,
            usage=Usage(
                input_tokens=int(usage.get("input_tokens") or 0),
                output_tokens=int(usage.get("output_tokens") or 0),
            ),
            ttft_ms=sw.ttft_ms,
            latency_ms=sw.elapsed_ms,
            finish_reason=finish,
        )
