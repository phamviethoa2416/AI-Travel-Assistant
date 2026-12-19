from __future__ import annotations

import uuid
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Any

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field

LABEL_KEY = "data_label"
FIELD_KEY = "data_field"
META_KEY = "travel_assistance"


# CREATED_AT_KEY = "created_at"

class DataLabel(StrEnum):
    PUBLIC = "public"
    PRIVATE = "private"
    SECRET = "secret"
    TRIP_CONTEXT = "trip_context"


class TrustTier(StrEnum):
    SELF_HOSTED = "self_hosted"
    THIRD_PARTY = "third_party"


class TaskType(StrEnum):
    INTENT = "intent"
    EXTRACTION = "extraction"
    TOOL_CALLING = "tool_calling"
    SYNTHESIS = "synthesis"
    PLANNING = "planning"
    EMBEDDING = "embedding"
    CHAT = "chat"


class Usage(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


@dataclass(frozen=True)
class TurnContext:
    user_id: uuid.UUID | None = None
    run_id: uuid.UUID | None = None
    task_type: TaskType = TaskType.CHAT
    target: str | None = None
    max_output_tokens: int = 1024


class TurnResult(BaseModel):
    content: str
    message_id: str | None = None
    target: str
    trust_tier: TrustTier | None = None
    usage: Usage = Field(default_factory=Usage)
    cost: Decimal = Field(default=Decimal(0), ge=0)
    currency: str = Field(min_length=3, max_length=3)
    model_calls: int = Field(default=1, ge=1)
    redactions: list[str] = Field(default_factory=list)
    budget_warning: bool = False


def label_message[M: BaseMessage](message: M, label: DataLabel, field: str | None = None) -> M:
    message.additional_kwargs[LABEL_KEY] = label.value
    if field:
        message.additional_kwargs[FIELD_KEY] = field
    return message


def call_metadata(message: BaseMessage) -> dict[str, Any]:
    meta = message.response_metadata.get(META_KEY)
    return meta if isinstance(meta, dict) else {}
