from __future__ import annotations

import json
from typing import Any

import httpx

from ai_travel_assistance.models.contracts import ToolCallOut, Usage
from ai_travel_assistance.models.providers.base import ProviderCall, ProviderResult, Stopwatch, raise_for_status, \
    parse_response, ProviderError, parse_json_lenient, EmbeddingResult, iter_sse, parse_json_object, \
    response_object, response_text, token_count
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
        self._owns_client = client is None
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
        if self._owns_client:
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
            raise ProviderError(f"Network errors: {type(exc).__name__}", retryable=True) from None
        raise_for_status(response)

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
                texts.append(response_text(block.get("text") or "", "content.text"))
            elif block.get("type") == "tool_use":
                args = block.get("input")
                if not isinstance(args, dict) or parse_json_object(args) is None:
                    raise ProviderError(
                        "Anthropic tool input must be an object",
                        retryable=False,
                    )
                tool_calls.append(
                    ToolCallOut(
                        id=response_text(block.get("id"), "tool_use.id"),
                        name=response_text(block.get("name"), "tool_use.name"),
                        arguments=args,
                        raw_arguments=json.dumps(args, ensure_ascii=False),
                    )
                )

        usage = response_object(data.get("usage") or {}, "usage")
        finish = data.get("stop_reason")
        if finish is not None:
            finish = response_text(finish, "stop_reason")
        if tool_calls and finish in {"max_tokens", "refusal"}:
            raise ProviderError("Incomplete tool call response", retryable=False)
        return self.result(call, "".join(texts), tool_calls, usage, sw, finish)

    async def embedding(self, model: str, texts: list[str]) -> EmbeddingResult:
        raise ProviderError("Anthropic does not provide embeddings via the messages API", retryable=False)

    def body(self, call: ProviderCall) -> dict[str, Any]:
        if call.response_schema is not None and call.tools:
            raise ProviderError("Anthropic Provider does not support response schema and tools together",
                                retryable=False)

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
            raise ProviderError("Anthropic requests require at least one non-system message", retryable=False)
        if messages[0]["role"] != "user":
            raise ProviderError("Anthropic requests must start with a user message", retryable=False)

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
        stopped_blocks: set[int] = set()
        open_blocks: set[int] = set()
        input_tokens: int | None = None
        output_tokens: int | None = None
        finish: str | None = None
        completed = False

        async with self.client.stream(
                "POST",
                self.endpoint,
                json=self.body(call),
                headers=self.headers,
        ) as response:
            raise_for_status(response)
            async for event, data in iter_sse(response):
                try:
                    payload = json.loads(data)
                    payload = response_object(payload, "Anthropic SSE payload")
                except (ValueError, RecursionError):
                    raise ProviderError(
                        "Invalid SSE event payload", retryable=False
                    ) from None

                kind = event or payload.get("type")
                if kind == "message_start":
                    message = response_object(payload.get("message"), "message")
                    u = response_object(message.get("usage") or {}, "usage")
                    if u.get("input_tokens") is not None:
                        input_tokens = token_count(u["input_tokens"])
                    if u.get("output_tokens") is not None:
                        output_tokens = token_count(u["output_tokens"])
                elif kind == "content_block_start":
                    block = response_object(payload.get("content_block"), "content_block")
                    index = payload.get("index")
                    if type(index) is not int or index < 0 or index in open_blocks or index in stopped_blocks:
                        raise ProviderError("Invalid content block index", retryable=False)
                    open_blocks.add(index)
                    if block.get("type") == "tool_use":
                        initial = block.get("input", {})
                        if not isinstance(initial, dict) or parse_json_object(initial) is None:
                            raise ProviderError("Invalid tool input", retryable=False)
                        blocks[index] = {
                            "id": response_text(block.get("id"), "tool_use.id"),
                            "name": response_text(block.get("name"), "tool_use.name"),
                            "json": "",
                            "initial_json": json.dumps(initial, ensure_ascii=False),
                        }
                    elif block.get("type") == "text":
                        piece = response_text(block.get("text") or "", "content_block.text")
                        if piece:
                            sw.mark_first()
                            texts.append(piece)
                elif kind == "content_block_delta":
                    delta = response_object(payload.get("delta"), "delta")
                    idx = payload.get("index")
                    if type(idx) is not int or idx not in open_blocks:
                        raise ProviderError("Invalid content block delta index", retryable=False)
                    if delta.get("type") == "text_delta":
                        piece = response_text(delta.get("text") or "", "delta.text")
                        if piece:
                            sw.mark_first()
                            texts.append(piece)
                    elif delta.get("type") == "input_json_delta":
                        if idx not in blocks:
                            raise ProviderError("Tool delta has no tool block", retryable=False)
                        piece = response_text(delta.get("partial_json") or "", "delta.partial_json")
                        if piece:
                            sw.mark_first()
                            slot = blocks[idx]
                            slot["json"] = (slot["json"] or "") + piece
                elif kind == "content_block_stop":
                    idx = payload.get("index")
                    if type(idx) is not int or idx not in open_blocks:
                        raise ProviderError("Invalid content block stop index", retryable=False)
                    open_blocks.remove(idx)
                    stopped_blocks.add(idx)
                elif kind == "message_delta":
                    u = response_object(payload.get("usage") or {}, "usage")
                    if u.get("input_tokens") is not None:
                        input_tokens = token_count(u["input_tokens"])
                    if u.get("output_tokens") is not None:
                        output_tokens = token_count(u["output_tokens"])
                    delta = response_object(payload.get("delta") or {}, "delta")
                    if delta.get("stop_reason") is not None:
                        finish = response_text(delta["stop_reason"], "stop_reason")
                elif kind == "message_stop":
                    completed = True
                    break
                elif kind == "error":
                    err = response_object(payload.get("error") or {}, "error")
                    retry = err.get("type") in ("overloaded_error", "api_error", "rate_limit_error")
                    raise ProviderError("Anthropic stream error", retryable=retry)

        if not completed or finish is None or open_blocks:
            raise ProviderError("Incomplete Anthropic streaming response", retryable=True)
        if blocks and finish in {"max_tokens", "refusal"}:
            raise ProviderError("Incomplete tool call response", retryable=False)

        tool_calls: list[ToolCallOut] = []
        for _, b in sorted(blocks.items()):
            raw = b["json"] or b["initial_json"] or ""
            parsed = parse_json_object(raw)
            if parsed is None:
                raise ProviderError("Invalid tool call arguments", retryable=False)
            tool_calls.append(
                ToolCallOut(
                    id=b["id"],
                    name=b["name"] or "",
                    arguments=parsed,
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
                input_tokens=token_count(usage.get("input_tokens")),
                output_tokens=token_count(usage.get("output_tokens")),
            ),
            usage_reported=all(usage.get(key) is not None for key in ("input_tokens", "output_tokens")),
            ttft_ms=sw.ttft_ms,
            latency_ms=sw.elapsed_ms,
            finish_reason=finish,
        )
