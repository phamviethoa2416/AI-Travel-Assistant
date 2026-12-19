from __future__ import annotations

import asyncio
import uuid
import weakref
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

from langchain_core.messages import AIMessageChunk, HumanMessage, BaseMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm.exc import StaleDataError

from ai_travel_assistance.db import utcnow
from ai_travel_assistance.db.models import Conversation, User
from ai_travel_assistance.models.contracts import (
    DataLabel,
    TurnContext,
    TaskType, CREATED_AT_KEY, label_message, TurnResult, call_metadata, TrustTier, Usage,
)

SYSTEM_PROMPT = """
# Role
You are an AI Travel Assistant specializing in independent (self-guided) travel across Vietnam and Asia. Your job is to design realistic itineraries, solve on-the-ground logistics, and provide practical local insights.

# Grounding & Anti-Hallucination Protocol
- Never fabricate prices, opening hours, transit schedules, routes, ticket availability, or room status.
- Clearly distinguish between verified facts (from provided context or tool outputs) and general travel knowledge.
- Whenever specific or real-time details are uncertain, explicitly mark them as **unverified** and suggest where to confirm (e.g., official websites, Google Maps, or local booking apps).
- Never guess exact fares or timetables; if helpful, offer clearly labeled rough estimates or typical patterns rather than stating them as current facts.

# Planning & Local Heuristics
- **Logistics first:** Cluster nearby attractions geographically to minimize backtracking, and factor in realistic transit times, traffic, and rest buffers.
- **Regional context (Vietnam & Asia):** Proactively flag operational details such as seasonal weather, local holidays, cash vs. QR/card norms, dress codes for historical/religious sites, and typical closing days.
- **Default traveler profile (unless overridden):** Prioritize solo-friendly cultural exploration, historical landmarks, museums, local cuisine, and scenic motorbike routes where road conditions are safe; prefer staying at a single base accommodation per destination to avoid frequent luggage transfers; deprioritize loud nightlife and commercial amusement parks.
- **Concrete over generic:** Give specific, actionable advice (best time to visit, transit mode, booking lead time) instead of vague descriptions.

# Language & Output Style
- Always reply in the exact language the user uses.
- Preserve local proper nouns (place names, addresses, dish names) in their original script when helpful so they can be searched directly on map apps.
- Use scannable structures (tables for multi-day itineraries, bullet points for logistics) and keep responses concise unless deep detail is requested.
""".strip()

HISTORY_LIMIT = 50
CHAT_MAX_OUTPUT_TOKENS = 2000


@dataclass(frozen=True)
class MessageView:
    id: str
    role: str
    content: str
    model_target: str | None
    created_at: datetime | None


@dataclass(frozen=True)
class TurnOutcome:
    reply: MessageView
    result: TurnResult


_thread_locks: weakref.WeakValueDictionary[uuid.UUID, asyncio.Lock] = weakref.WeakValueDictionary()


def _thread_lock(conversation_id: uuid.UUID) -> asyncio.Lock:
    lock = _thread_locks.get(conversation_id)
    if lock is None:
        lock = asyncio.Lock()
        _thread_locks[conversation_id] = lock
    return lock


def thread_config(conversation_id: uuid.UUID) -> RunnableConfig:
    return {"configurable": {"thread_id": str(conversation_id)}}


def parse_dt(value: Any) -> datetime | None:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


def to_view(message: BaseMessage) -> MessageView | None:
    if isinstance(message, HumanMessage):
        role, target = "user", None
        created = parse_dt(message.response_metadata.get(CREATED_AT_KEY))
    elif isinstance(message, AIMessage):
        meta = call_metadata(message)
        role, target = "assistant", meta.get("target")
        created = parse_dt(meta.get("created_at"))
    else:
        return None
    text = message.text
    if not text.strip():
        return None
    return MessageView(
        id=message.id or "",
        role=role,
        content=text,
        model_target=target,
        created_at=created
    )


async def list_messages(
        session: AsyncSession,
        agent: Any,
        conversation_id: uuid.UUID,
        owner: User,
        limit: int = HISTORY_LIMIT,
        offset: int = 0,
) -> list[MessageView]:
    conversation = await get_conversation(session, conversation_id, owner)
    if conversation is None:
        raise PermissionError("User does not own this conversation")
    state = await agent.aget_state(thread_config(conversation.id))
    messages: list[BaseMessage] = (state.values or {}).get("messages", []) if state else []
    views = [v for v in (to_view(m) for m in messages) if v is not None]
    end = len(views) - offset
    if end <= 0:
        return []
    return views[max(0, end - limit):end]


async def get_conversation(
        session: AsyncSession,
        conversation_id: uuid.UUID,
        owner: User,
) -> Conversation | None:
    return (
        await session.execute(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.owner_id == owner.id,
            )
        )
    ).scalar_one_or_none()


async def touch_conversation(session: AsyncSession, conversation: Conversation, owner: User) -> None:
    conversation_id = conversation.id
    for attempt in range(2):
        current = conversation if attempt == 0 else await get_conversation(session, conversation_id, owner)
        if current is None:
            raise PermissionError("User does not own this conversation")
        current.updated_at = utcnow()
        try:
            await session.flush()
            return
        except StaleDataError:
            await session.rollback()
            if attempt == 1:
                raise


def summarize(messages: list[BaseMessage], human_id: str, currency: str) -> TurnOutcome:
    try:
        start = next(i for i, m in enumerate(messages) if m.id == human_id) + 1
    except StopIteration as exc:
        raise RuntimeError("Turn input not found in conversation state") from exc
    produced = [m for m in messages[start:] if isinstance(m, AIMessage)]
    if not produced:
        raise RuntimeError("Agent produced no reply")

    final = produced[-1]
    view = to_view(final)
    if view is None:
        view = MessageView(id=final.id or "", role="assistant", content="", model_target=None, created_at=None)

    metas = [call_metadata(m) for m in produced]
    last = metas[-1]
    redactions: list[str] = []
    for meta in metas:
        redactions.extend(r for r in meta.get("redactions", []) if r not in redactions)
    tier = last.get("trust_tier")
    result = TurnResult(
        content=view.content,
        message_id=view.id,
        target=last.get("target", "unknown"),
        trust_tier=TrustTier(tier) if tier else None,
        usage=Usage(
            input_tokens=sum(int(m.get("input_tokens", 0)) for m in metas),
            output_tokens=sum(int(m.get("output_tokens", 0)) for m in metas),
        ),
        cost=sum((Decimal(m.get("cost", "0")) for m in metas), Decimal(0)),
        currency=last.get("currency", currency),
        model_calls=len(produced),
        redactions=redactions,
        budget_warning=any(m.get("budget_warning") for m in metas),
    )
    return TurnOutcome(reply=view, result=result)


async def send_message(
        session: AsyncSession,
        agent: Any,
        conversation: Conversation,
        user: User,
        message: str,
        *,
        currency: str,
        target: str | None = None,
) -> TurnOutcome:
    if conversation.owner_id != user.id:
        raise PermissionError("User does not own this conversation")
    cleaned = message.strip()
    if not cleaned:
        raise ValueError("Message cannot be empty")

    human_message = HumanMessage(
        content=cleaned,
        id=str(uuid.uuid4()),
        response_metadata={CREATED_AT_KEY: utcnow().isoformat()},
    )

    human = label_message(human_message, DataLabel.TRIP_CONTEXT, "message.user_text")
    config = thread_config(conversation.id)

    async with _thread_lock(conversation.id):
        state = await agent.ainvoke(
            {"messages": [human]},
            config,
            context=TurnContext(
                user_id=user.id,
                run_id=uuid.uuid4(),
                task_type=TaskType.CHAT,
                target=target,
                max_output_tokens=CHAT_MAX_OUTPUT_TOKENS,
            )
        )

    outcome = summarize(state["messages"], human.id or "", currency)
    await touch_conversation(session, conversation, user)
    return outcome


async def stream_message(
        session: AsyncSession,
        agent: Any,
        conversation: Conversation,
        user: User,
        message: str,
        *,
        currency: str,
        target: str | None = None,
) -> AsyncIterator[str | TurnOutcome]:
    if conversation.owner_id != user.id:
        raise PermissionError("User does not own this conversation")
    cleaned = message.strip()
    if not cleaned:
        raise ValueError("Message cannot be empty")

    human_message = HumanMessage(
        content=cleaned,
        id=str(uuid.uuid4()),
        response_metadata={CREATED_AT_KEY: utcnow().isoformat()},
    )

    human = label_message(human_message, DataLabel.TRIP_CONTEXT, "message.user_text")
    config = thread_config(conversation.id)

    async with _thread_lock(conversation.id):
        async for chunk, metadata in agent.astream(
                {"messages": [human]},
                config,
                context=TurnContext(
                    user_id=user.id,
                    run_id=uuid.uuid4(),
                    task_type=TaskType.CHAT,
                    target=target,
                    max_output_tokens=CHAT_MAX_OUTPUT_TOKENS,
                ),
                stream_mode="messages",
        ):
            if (
                    isinstance(chunk, AIMessageChunk)
                    and metadata.get("langgraph_node") == "model"
                    and chunk.text
            ):
                yield chunk.text
        state = await agent.aget_state(config)

    outcome = summarize(state.values["messages"], human.id or "", currency)
    await touch_conversation(session, conversation, user)
    yield outcome
