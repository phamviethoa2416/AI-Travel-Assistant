from __future__ import annotations

import logging
import time
from typing import Any, Callable, Awaitable, cast, TYPE_CHECKING

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import trim_messages, AnyMessage, AIMessage
from langgraph.errors import GraphBubbleUp

from ai_travel_assistance.db import utcnow
from ai_travel_assistance.models.contracts import TurnContext, META_KEY, Usage
from ai_travel_assistance.models.policies.budget import estimate_cost, UnpricedTarget, BudgetExceeded, token_cost
from ai_travel_assistance.models.policies.outbound import OutboundBlocked

if TYPE_CHECKING:
    from ai_travel_assistance.models.gateway import ModelGateway

logger = logging.getLogger(__name__)


class RoutingPolicyMiddleware(AgentMiddleware[Any, TurnContext]):
    def __init__(self, gateway: ModelGateway) -> None:
        super().__init__()
        self.gateway = gateway

    def wrap_model_call(
            self,
            request: ModelRequest[TurnContext],
            handler: Callable[[ModelRequest[TurnContext]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        raise NotImplementedError("Use the async API (ainvoke/astream) with this agent")

    async def awrap_model_call(
            self,
            request: ModelRequest[TurnContext],
            handler: Callable[[ModelRequest[TurnContext]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        from ai_travel_assistance.models.gateway import GatewayError

        gw = self.gateway
        ctx = request.runtime.context if request.runtime and request.runtime.context else TurnContext()

        history = trim_messages(
            request.messages,
            max_tokens=gw.history_limit,
            token_counter=len,
            strategy="last",
            start_on="human",
            allow_partial=False,
        ) or list(request.messages)
        reasons: list[str] = []

        for target in gw.chain(ctx.task_type, ctx.target):
            cause = gw.unsupported(
                target,
                needs_tools=bool(request.tools),
                needs_schema=request.response_format is not None,
            )
            if cause:
                reasons.append(f"{target.name}: {cause}")
                continue

            try:
                rendered = gw.policy.render_messages(
                    history, target.trust_tier, system_message=request.system_message
                )
            except OutboundBlocked as exc:
                reasons.append(f"{target.name}: blocked by outbound policy ({exc})")
                continue

            estimate = estimate_cost(target, rendered.prompt_chars, ctx.max_output_tokens)
            started = time.perf_counter()
            try:
                async with gw.budget.hold(target, estimate) as budget_warning:
                    response = await handler(
                        request.override(
                            model=gw.chat_model(target, ctx.max_output_tokens),
                            messages=cast("list[AnyMessage]", rendered.messages),
                            system_message=rendered.system_message,
                        )
                    )
            except GraphBubbleUp:
                raise
            except UnpricedTarget as exc:
                reasons.append(f"{target.name}: {exc}")
                continue
            except BudgetExceeded as exc:
                if exc.scope == "request":
                    reasons.append(f"{target.name}: {exc}")
                    continue
                raise
            except Exception as exc:
                logger.warning("Target '%s' failed: %s", target.name, exc)
                reasons.append(f"{target.name}: {type(exc).__name__}: {exc}")
                continue

            metas = [meta for m in response.result if (meta := getattr(m, "usage_metadata", None))]
            usage, reported = (
                Usage(
                    input_tokens=sum(int(m.get("input_tokens", 0)) for m in metas),
                    output_tokens=sum(int(m.get("output_tokens", 0)) for m in metas),
                ),
                True,
            ) if metas else (
                Usage(
                    input_tokens=rendered.prompt_chars // 3 + 1,
                    output_tokens=sum(len(m.text) for m in response.result if isinstance(m, AIMessage)) // 3 + 1,
                ),
                False,
            )

            cost = token_cost(target, usage)
            await gw.record(target, ctx=ctx, usage=usage, cost=cost)

            meta = {
                "target": target.name,
                "model": target.model,
                "trust_tier": target.trust_tier.value,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "usage_reported": reported,
                "cost": str(cost),
                "currency": gw.budget.currency,
                "redactions": rendered.redaction_summary(),
                "budget_warning": bool(budget_warning),
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "attempts": len(reasons) + 1,
                "created_at": utcnow().isoformat(),
            }

            response.result = [
                m.model_copy(update={"response_metadata": {**m.response_metadata, META_KEY: meta}})
                if isinstance(m, AIMessage)
                else m
                for m in response.result
            ]
            return response

        raise GatewayError("No model target could handle the request", reasons=reasons)
