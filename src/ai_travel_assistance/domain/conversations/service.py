from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm.exc import StaleDataError

from ai_travel_assistance.db.base import utcnow
from ai_travel_assistance.db.models import Conversation, Message, User
from ai_travel_assistance.models.contracts import (
    DataLabel,
    ModelRequest,
    ModelResponse,
    PromptMessage,
    PromptPart,
    TaskType,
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


async def list_messages(
        session: AsyncSession,
        conversation_id: uuid.UUID,
        owner: User,
        limit: int = HISTORY_LIMIT,
        offset: int = 0,
) -> list[Message]:
    conversation = await get_conversation(session, conversation_id, owner)
    if conversation is None:
        raise PermissionError("User does not own this conversation")
    rows = (
        await session.execute(
            select(Message)
            .where(Message.conversation_id == conversation.id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .offset(offset)
            .limit(limit)
        )
    ).scalars().all()
    return list(reversed(rows))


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


async def get_recent_messages(
        session: AsyncSession,
        conversation_id: uuid.UUID,
        owner: User,
        limit: int = HISTORY_LIMIT,
) -> list[Message]:
    return await list_messages(session, conversation_id, owner, limit=limit, offset=0)


def build_prompt(history: list[Message], new_text: str) -> list[PromptMessage]:
    messages = [PromptMessage.text("system", SYSTEM_PROMPT)]
    for message in history[-HISTORY_LIMIT:]:
        if message.role == "user":
            messages.append(
                PromptMessage(
                    role="user",
                    parts=[
                        PromptPart(
                            text=message.content,
                            label=DataLabel.TRIP_CONTEXT,
                            field="message.user_text",
                        )
                    ],
                )
            )
        elif message.role == "assistant":
            messages.append(
                PromptMessage.text(
                    "assistant",
                    message.content,
                    label=DataLabel.TRIP_CONTEXT,
                )
            )
        elif message.role == "system":
            messages.append(
                PromptMessage.text(
                    "system",
                    message.content,
                    label=DataLabel.TRIP_CONTEXT,
                )
            )
        else:
            raise ValueError(f"Unknown message role: {message.role}")

    messages.append(
        PromptMessage(
            role="user",
            parts=[
                PromptPart(
                    text=new_text,
                    label=DataLabel.TRIP_CONTEXT,
                    field="message.user_text",
                )
            ],
        )
    )
    return messages


async def send_message(
        session: AsyncSession,
        gateway: ModelGateway,
        conversation: Conversation,
        user: User,
        message: str,
        target: str | None = None,
) -> tuple[Message, ModelResponse]:
    if conversation.owner_id != user.id:
        raise PermissionError("User does not own this conversation")

    cleaned_message = message.strip()
    if not cleaned_message:
        raise ValueError("Message cannot be empty")

    history = await get_recent_messages(session, conversation.id, user, limit=HISTORY_LIMIT)
    prompt = build_prompt(history, cleaned_message)

    now = utcnow()
    session.add(
        Message(
            conversation_id=conversation.id,
            role="user",
            content=cleaned_message,
            created_at=now,
        )
    )
    conversation.updated_at = now
    await session.flush()

    response = await gateway.generate(
        ModelRequest(
            task_type=TaskType.CHAT,
            messages=prompt,
            user_id=user.id,
            max_output_tokens=2000,
        ),
        target=target,
    )

    conversation_id = conversation.id
    reply: Message | None = None
    for attempt in range(2):
        current = (
            conversation
            if attempt == 0
            else await get_conversation(session, conversation_id, user)
        )
        if current is None:
            raise PermissionError("User does not own this conversation")
        if attempt == 1:
            session.add(
                Message(
                    conversation_id=current.id,
                    role="user",
                    content=cleaned_message,
                    created_at=now,
                )
            )

        draft = Message(
            conversation_id=current.id,
            role="assistant",
            content=response.content,
            model_target=response.target,
            created_at=utcnow(),
        )
        session.add(draft)
        current.updated_at = draft.created_at
        try:
            await session.flush()
            reply = draft
            break
        except StaleDataError:
            await session.rollback()
            if attempt == 1:
                raise

    if reply is None:
        raise RuntimeError("Assistant reply was not persisted")
    return reply, response
