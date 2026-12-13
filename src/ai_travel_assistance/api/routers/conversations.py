from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, status, HTTPException, Query
from sqlalchemy import select

from ai_travel_assistance.api.deps import CurrentUser, GatewayDep, SessionDep
from ai_travel_assistance.api.models import (
    ChatReply,
    ConversationIn,
    ConversationOut,
    MessageIn,
    MessageOut,
)
from ai_travel_assistance.db.models import Conversation, Message
from ai_travel_assistance.domain.conversations.service import (
    HISTORY_LIMIT,
    get_conversation,
    list_messages as load_messages,
    send_message,
)
from ai_travel_assistance.domain.users.service import ROLE_ADMIN

router = APIRouter(tags=["conversations"])
logger = logging.getLogger(__name__)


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
        limit: int = Query(default=HISTORY_LIMIT, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
) -> list[Message]:
    try:
        return await load_messages(
            session, conversation_id, user, limit=limit, offset=offset
        )
    except PermissionError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Not found") from exc


@router.post("/conversations/{conversation_id}/messages", response_model=ChatReply)
async def post_message(
        conversation_id: uuid.UUID,
        body: MessageIn,
        user: CurrentUser,
        session: SessionDep,
        gateway: GatewayDep,
) -> ChatReply:
    conv = await get_conversation(session, conversation_id, user)
    if conv is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Not found")
    if body.target and user.role.name != ROLE_ADMIN:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, detail="Only admins can select a model target"
        )
    try:
        reply, response = await send_message(
            session, gateway, conv, user, body.content, body.target
        )
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Not found") from exc
    except GatewayError as exc:
        logger.warning("No target could handle the request: %s", exc.reasons)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No models are currently available, please try again",
        ) from exc

    return ChatReply(
        message=MessageOut.model_validate(reply),
        target=response.target,
        cost=response.cost,
        currency=response.currency,
        redactions=response.redactions,
        budget_warning=response.budget_warning,
    )
