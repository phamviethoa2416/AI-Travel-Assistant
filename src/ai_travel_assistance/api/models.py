from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, Field, ConfigDict, field_validator

from ai_travel_assistance.domain.users.security import MIN_PASSWORD_LENGTH


class Login(BaseModel):
    email: str = Field(min_length=3, max_length=255)
    password: str = Field(min_length=MIN_PASSWORD_LENGTH, max_length=255)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if "@" not in cleaned or cleaned.startswith("@") or cleaned.endswith("@"):
            raise ValueError("Invalid email address")
        return cleaned


class User(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    email: str
    display_name: str | None = None
    role: str | None = None

    @field_validator("role", mode="before")
    @classmethod
    def role_name(cls, value: object) -> object:
        name = getattr(value, "name", None)
        if isinstance(name, str):
            return name
        return value


class MessageIn(BaseModel):
    content: str = Field(min_length=1, max_length=10_000)
    target: str | None = Field(
        default=None,
        max_length=80,
        description="Optional model target override (admin only).",
    )

    @field_validator("content")
    @classmethod
    def content_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty")
        return cleaned


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    role: str
    content: str
    model_target: str | None
    created_at: datetime | None


class ConversationIn(BaseModel):
    title: str | None = Field(
        default=None,
        max_length=200,
        description="The title of the conversation.",
    )

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    title: str | None
    created_at: datetime
    updated_at: datetime


class ChatReply(BaseModel):
    message: MessageOut
    target: str
    cost: Decimal
    currency: str
    redactions: list[str]
    budget_warning: bool
    model_calls: int = 1


class CostSummary(BaseModel):
    currency: str
    month_to_date: Decimal
    soft_cap: Decimal
    hard_cap: Decimal
    by_type: dict[str, Decimal]
