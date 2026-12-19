from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Sequence
from decimal import Decimal
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, AgentMiddleware
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.types import Checkpointer

from ai_travel_assistance.models.contracts import TaskType, TurnContext, Usage
from ai_travel_assistance.models.policies.budget import BudgetGuard, LedgerEntry, estimate_cost, UnpricedTarget, \
    BudgetExceeded, token_cost
from ai_travel_assistance.models.policies.middleware import RoutingPolicyMiddleware
from ai_travel_assistance.models.policies.outbound import OutboundPolicy, OutboundBlocked
from ai_travel_assistance.models.providers.factory import build_chat_model, build_embeddings
from ai_travel_assistance.models.registry import ModelTarget, ModelsConfig, RoutingTable

logger = logging.getLogger(__name__)

ChatModelFactory = Callable[[ModelTarget, int], BaseChatModel]
EmbeddingsFactory = Callable[[ModelTarget], Embeddings]


class GatewayError(RuntimeError):
    def __init__(self, message: str, *, reasons: list[str] | None = None) -> None:
        super().__init__(message)
        self.reasons: list[str] = list(reasons or [])


class ModelGateway:
    def __init__(
            self,
            models: ModelsConfig,
            routing: RoutingTable,
            policy: OutboundPolicy,
            budget: BudgetGuard,
            *,
            chat_model_factory: ChatModelFactory = build_chat_model,
            embeddings_factory: EmbeddingsFactory = build_embeddings,
            history_limit: int = 50,
            model_call_limit: int = 10,
    ) -> None:
        self.targets = models.by_name()
        self.routing = routing
        self.policy = policy
        self.budget = budget
        self.history_limit = history_limit
        self.model_call_limit = model_call_limit
        self.chat_factory = chat_model_factory
        self.embeddings_factory = embeddings_factory
        self.chat_models: dict[tuple[str, int], BaseChatModel] = {}
        self.embeddings: dict[str, Embeddings] = {}

    def chain(self, task: TaskType, forced: str | None = None) -> list[ModelTarget]:
        if forced:
            if forced not in self.targets:
                raise GatewayError("Unknown target", reasons=[forced])
            return [self.targets[forced]]
        route = self.routing.routes.get(task) or self.routing.routes.get(TaskType.CHAT)
        if route is None:
            raise GatewayError("No route configured", reasons=[task.value])
        return [self.targets[name] for name in route.chain()]

    @staticmethod
    def unsupported(target: ModelTarget, *, needs_tools: bool, needs_schema: bool) -> str | None:
        if not target.enabled:
            return "disabled"
        if needs_tools and "tools" not in target.capabilities:
            return "does not support tool calling"
        if needs_schema and not ({"json_schema", "tools"} & target.capabilities):
            return "does not support structured output"
        return None

    def chat_model(self, target: ModelTarget, max_output_tokens: int) -> BaseChatModel:
        key = (target.name, max_output_tokens)
        if key not in self.chat_models:
            self.chat_models[key] = self.chat_factory(target, max_output_tokens)
        return self.chat_models[key]

    def build_agent(
            self,
            *,
            system_prompt: str | None = None,
            tools: Sequence[BaseTool | Callable[..., Any]] = (),
            response_format: Any = None,
            checkpointer: Checkpointer = None,
            name: str = "travel_assistant",
    ) -> Any:
        primary = self.chain(TaskType.CHAT)[0]
        middleware: list[AgentMiddleware[Any, Any]] = [
            ModelCallLimitMiddleware(run_limit=self.model_call_limit, exit_behavior="end"),
            RoutingPolicyMiddleware(self),
        ]
        return create_agent(
            model=self.chat_model(primary, 1024),
            tools=list(tools),
            system_prompt=system_prompt,
            middleware=middleware,
            response_format=response_format,
            context_schema=TurnContext,
            checkpointer=checkpointer,
            name=name,
        )

    async def record(
            self,
            target: ModelTarget,
            *,
            ctx: TurnContext,
            usage: Usage,
            cost: Decimal,
            task_type: TaskType | None = None,
    ) -> None:
        await self.budget.ledger.record(
            LedgerEntry(
                kind="model_tokens",
                target=target.name,
                model=target.model,
                amount=cost,
                currency=self.budget.currency,
                user_id=ctx.user_id,
                run_id=ctx.run_id,
                task_type=(task_type or ctx.task_type).value,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                quantity=Decimal(usage.input_tokens + usage.output_tokens),
            )
        )

    async def embedding(
            self,
            texts: list[str],
            *,
            target: str | None = None,
            user_id: uuid.UUID | None = None,
            run_id: uuid.UUID | None = None,
    ) -> tuple[list[list[float]], ModelTarget]:
        reasons: list[str] = []
        ctx = TurnContext(user_id=user_id, run_id=run_id, task_type=TaskType.EMBEDDING)

        for t in self.chain(TaskType.EMBEDDING, target):
            if not t.enabled or "embeddings" not in t.capabilities:
                reasons.append(f"{t.name}: embeddings not supported")
                continue
            try:
                rendered = self.policy.check_texts(texts, t.trust_tier)
                prompt_chars = sum(len(x) for x in rendered.texts)
                async with self.budget.hold(t, estimate_cost(t, prompt_chars, 0)):
                    if t.name not in self.embeddings:
                        self.embeddings[t.name] = self.embeddings_factory(t)
                    vectors = await self.embeddings[t.name].aembed_documents(rendered.texts)
            except (OutboundBlocked, UnpricedTarget) as exc:
                reasons.append(f"{t.name}: {exc}")
                continue
            except BudgetExceeded as exc:
                if exc.scope == "request":
                    reasons.append(f"{t.name}: {exc}")
                    continue
                raise
            except Exception as exc:
                logger.warning("Embedding target '%s' failed: %s", t.name, exc)
                reasons.append(f"{t.name}: {type(exc).__name__}: {exc}")
                continue

            usage = Usage(input_tokens=prompt_chars // 3 + 1)
            await self.record(t, ctx=ctx, usage=usage, cost=token_cost(t, usage))
            return vectors, t

        raise GatewayError("No embedding target is available", reasons=reasons)

    async def aclose(self) -> None:
        self.chat_models.clear()
        self.embeddings.clear()
