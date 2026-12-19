from __future__ import annotations

import json
import os
import re
from decimal import Decimal
from pathlib import Path
from typing import Literal, Any
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, field_validator, model_validator
from pydantic import Field

from ai_travel_assistance.models.contracts import TrustTier, TaskType

Capability = Literal[
    "chat",
    "json_schema",
    "tools",
    "embeddings",
    "vision",
    "streaming"
]

RESERVED_BODY_FIELDS = frozenset({
    "model",
    "messages",
    "system",
    "stream",
    "stream_options",
    "temperature",
    "max_tokens",
    "max_completion_tokens",
    "response_format",
    "tools",
    "tool_choice",
})


def _default_caps() -> set[Capability]:
    return {"chat"}


class Pricing(BaseModel):
    currency: str = Field(default="USD", min_length=3, max_length=3)
    input_per_mtok: Decimal = Field(ge=0)
    output_per_mtok: Decimal = Field(ge=0)
    source_url: str | None = None
    checked_at: str | None = None

    @field_validator("currency")
    @classmethod
    def upper_currency(cls, value: str) -> str:
        return value.upper()


class ModelTarget(BaseModel):
    name: str = Field(min_length=1)
    type: Literal["openai_compatible", "anthropic"]
    model: str = Field(min_length=1)
    trust_tier: TrustTier
    base_url: str | None = None
    api_key_env: str | None = None
    enabled: bool = True
    capabilities: set[Capability] = Field(default_factory=_default_caps)
    cost_model: Literal["per_token", "per_gpu_hour", "free"] = "per_token"
    pricing: Pricing | None = None
    timeout: float = Field(default=120.0, gt=0)
    connect_timeout: float = Field(default=5.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    max_tokens_param: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    stream: bool = True
    supports_stream_usage: bool = True
    supports_temperature: bool = True
    extra_body: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra request body fields (e.g. chat_template_kwargs for vLLM)",
    )
    notes: str | None = None

    @model_validator(mode="after")
    def check(self) -> ModelTarget:
        if not self.base_url or not self.base_url.strip():
            raise ValueError(f"target '{self.name}': base_url is required")

        url = urlsplit(self.base_url)

        if url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError(f"target '{self.name}': invalid base_url")

        if self.type == "anthropic":
            if "embeddings" in self.capabilities:
                raise ValueError(f"target '{self.name}': Anthropic does not support embeddings")
            if self.enabled and not self.api_key_env:
                raise ValueError(f"target '{self.name}': api_key_env is required")
        if (
                self.enabled
                and self.cost_model == "per_token"
                and self.pricing is None
        ):
            raise ValueError(f"target '{self.name}': pricing is required")

        conflicts = RESERVED_BODY_FIELDS.intersection(self.extra_body)

        if conflicts:
            raise ValueError(f"target '{self.name}': reserved extra_body fields: {', '.join(sorted(conflicts))}")

        return self

    def api_key(self) -> str | None:
        if not self.api_key_env:
            return None
        val = os.environ.get(self.api_key_env)
        return val.strip() if val and val.strip() else None


class Route(BaseModel):
    primary: str = Field(min_length=1)
    fallbacks: list[str] = Field(default_factory=list)

    def chain(self) -> list[str]:
        seen: set[str] = set()
        ordered: list[str] = []
        for name in (self.primary, *self.fallbacks):
            if name not in seen:
                seen.add(name)
                ordered.append(name)
        return ordered


class RoutingTable(BaseModel):
    version: str
    status: Literal["provisional", "benchmarked"] = "provisional"
    routes: dict[TaskType, Route]


class ModelsConfig(BaseModel):
    targets: list[ModelTarget]

    def by_name(self) -> dict[str, ModelTarget]:
        return {t.name: t for t in self.targets}


_ENV_REF = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?}")


def load_models_config(path: Path) -> ModelsConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        raise ValueError(f"Models config file is empty: {path}")

    expanded_json = _ENV_REF.sub(
        lambda m: json.dumps(os.environ.get(m.group(1)) or (m.group(2) or ""))[1:-1],
        json.dumps(raw),
    )
    cfg = ModelsConfig.model_validate_json(expanded_json)
    names = [t.name for t in cfg.targets]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate target names found in {path}")
    return cfg


def load_routing(path: Path, models: ModelsConfig) -> RoutingTable:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        raise ValueError(f"Routing config file is empty: {path}")
    table = RoutingTable.model_validate(raw)
    known = models.by_name()
    for task, route in table.routes.items():
        for name in route.chain():
            if name not in known:
                raise ValueError(
                    f"routing '{task.value}': target '{name}' is not defined in models.yaml"
                )
    return table
