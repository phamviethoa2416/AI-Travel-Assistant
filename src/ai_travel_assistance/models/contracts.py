from __future__ import annotations

import uuid
from decimal import Decimal
from enum import StrEnum
from typing import Literal, Any

from pydantic import BaseModel, Field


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


class PromptPart(BaseModel):
    text: str
    label: DataLabel = DataLabel.PUBLIC
    field: str | None = Field(
        default=None,
        description=(
            "Field domain name, used for labeling and auditing purposes. "
            "If not provided, the field will be inferred from the context."
        ),
    )


class PromptMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    parts: list[PromptPart] = Field(min_length=1)

    @classmethod
    def text(
            cls,
            role: Literal["system", "user", "assistant"],
            text: str,
            label: DataLabel = DataLabel.PUBLIC,
            field: str | None = None,
    ) -> PromptMessage:
        return cls(
            role=role,
            parts=[
                PromptPart(
                    text=text,
                    label=label,
                    field=field,
                )
            ],
        )


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ToolSpec(BaseModel):
    name: str = Field(min_length=1)
    description: str
    parameters: dict[str, Any]


class ToolCallOut(BaseModel):
    id: str | None = None
    name: str = Field(min_length=1)
    arguments: dict[str, Any]
    raw_arguments: str = ""


class Usage(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


class ModelRequest(BaseModel):
    task_type: TaskType
    messages: list[PromptMessage] = Field(min_length=1)
    response_schema: dict[str, Any] | None = None
    schema_name: str = Field(default="result", min_length=1)
    tools: list[ToolSpec] = Field(default_factory=list)
    max_output_tokens: int = Field(default=1024, gt=0)
    temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)
    user_id: uuid.UUID | None = None
    run_id: uuid.UUID | None = None


class ModelResponse(BaseModel):
    target: str
    model: str
    trust_tier: TrustTier | None = None
    content: str
    data: Any | None = None
    tool_calls: list[ToolCallOut] = Field(default_factory=list)
    usage: Usage
    usage_reported: bool = False
    cost: Decimal = Field(ge=0)
    currency: str = Field(min_length=3, max_length=3)
    latency_ms: float = Field(ge=0.0)
    ttft_ms: float | None = Field(default=None, ge=0.0)
    finish_reason: str | None = None
    schema_valid: bool | None = None
    attempts: int = Field(default=1, ge=1)
    redactions: list[str] = Field(default_factory=list)
    budget_warning: bool = False
