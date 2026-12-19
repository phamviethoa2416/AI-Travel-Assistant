from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, status, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import select

from ai_travel_assistance.api.deps import CurrentUser, SessionDep, AgentDep, SettingsDep
from ai_travel_assistance.api.models import (
    ChatReply,
    ConversationIn,
    ConversationOut,
    MessageIn,
    MessageOut,
)
from ai_travel_assistance.db.models import Conversation
from ai_travel_assistance.domain.conversations.service import (
    HISTORY_LIMIT,
    list_messages as load_messages,
    send_message, get_conversation, TurnOutcome, stream_message,
)
from ai_travel_assistance.domain.users.service import ROLE_ADMIN
from ai_travel_assistance.models.gateway import GatewayError
from ai_travel_assistance.models.policies.budget import BudgetExceeded

router = APIRouter(tags=["conversations"])
logger = logging.getLogger(__name__)


def chat_reply(outcome: TurnOutcome) -> ChatReply:
    res = outcome.result
    return ChatReply(
        message=MessageOut.model_validate(outcome.reply),
        target=res.target,
        cost=res.cost,
        currency=res.currency,
        redactions=res.redactions,
        budget_warning=res.budget_warning,
        model_calls=res.model_calls,
    )


@router.post("/conversations", response_model=ConversationOut, status_code=status.HTTP_201_CREATED)
async def create_conversation(
        body: ConversationIn,
        user: CurrentUser,
        session: SessionDep,
) -> Conversation:
    conv = Conversation(owner_id=user.id, title=body.title or "New Conversation")
    session.add(conv)
    await session.flush()
    await session.refresh(conv)
    return conv


@router.get("/conversations", response_model=list[ConversationOut])
async def list_conversations(
        user: CurrentUser,
        session: SessionDep,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
) -> list[Conversation]:
    rows = await session.execute(
        select(Conversation)
        .where(Conversation.owner_id == user.id)
        .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(rows.scalars())


@router.get("/conversations/{conversation_id}/messages", response_model=list[MessageOut])
async def list_messages(
        conversation_id: uuid.UUID,
        user: CurrentUser,
        session: SessionDep,
        agent: AgentDep,
        limit: int = Query(default=HISTORY_LIMIT, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
) -> list[MessageOut]:
    try:
        views = await load_messages(session, agent, conversation_id, user, limit=limit, offset=offset)
    except PermissionError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Not found") from exc
    return [MessageOut.model_validate(v) for v in views]


@router.post("/conversations/{conversation_id}/messages", response_model=ChatReply)
async def post_message(
        conversation_id: uuid.UUID,
        body: MessageIn,
        user: CurrentUser,
        session: SessionDep,
        settings: SettingsDep,
        agent: AgentDep,
) -> ChatReply:
    conv = await get_conversation(session, conversation_id, user)
    if conv is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Not found")
    if body.target and user.role.name != ROLE_ADMIN:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, detail="Only admins can select a model target"
        )

    try:
        outcome = await send_message(
            session, agent, conv, user, body.content, currency=settings.budget_currency, target=body.target
        )
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Not found") from exc
    except BudgetExceeded as exc:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, detail=f"Budget exceeded: {exc}") from exc
    except GatewayError as exc:
        logger.warning("No target could handle the request: %s", exc.reasons)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="No models are currently available, please try again") from exc
    return chat_reply(outcome)


def sse(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


@router.post("/conversations/{conversation_id}/messages/stream")
async def post_message_stream(
        conversation_id: uuid.UUID,
        body: MessageIn,
        request: Request,
        user: CurrentUser,
        session: SessionDep,
        settings: SettingsDep,
        agent: AgentDep,
) -> StreamingResponse:
    conv = await get_conversation(session, conversation_id, user)
    if conv is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Not found")
    if body.target and user.role.name != ROLE_ADMIN:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, detail="Only admins can select a model target"
        )

    sessionmaker = request.app.state.sessionmaker

    async def events() -> AsyncIterator[str]:
        async with sessionmaker() as stream_session:
            owned = await get_conversation(stream_session, conv.id, user)
            if owned is None:
                yield sse("error", {"detail": "Not found"})
                return
            try:
                async for item in stream_message(
                        stream_session, agent, owned, user, body.content,
                        currency=settings.budget_currency, target=body.target,
                ):
                    if isinstance(item, str):
                        yield sse("token", {"delta": item})
                    else:
                        await stream_session.commit()
                        yield sse("done", chat_reply(item).model_dump(mode="json"))
            except BudgetExceeded as exc:
                yield sse("error", {"detail": f"Budget exceeded: {exc}"})
            except GatewayError as exc:
                logger.warning("No target could handle the request: %s", exc.reasons)
                yield sse("error", {"detail": "No models are currently available, please try again"})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
