from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Any, cast

import yaml
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage, ToolMessage
from pydantic import BaseModel, Field

from ai_travel_assistance.models.contracts import DataLabel, TrustTier, LABEL_KEY, FIELD_KEY
from ai_travel_assistance.models.policies.scanner import scan, ScanResult

SEVERITY: dict[DataLabel, int] = {
    DataLabel.PUBLIC: 0,
    DataLabel.TRIP_CONTEXT: 1,
    DataLabel.PRIVATE: 2,
    DataLabel.SECRET: 3,
}

DEFAULT_LABELS: dict[type[BaseMessage], tuple[DataLabel, str | None]] = {
    SystemMessage: (DataLabel.PUBLIC, None),
    HumanMessage: (DataLabel.TRIP_CONTEXT, "message.user_text"),
    AIMessage: (DataLabel.TRIP_CONTEXT, None),
    ToolMessage: (DataLabel.PUBLIC, None),
}

POLICY_KEYS = frozenset({LABEL_KEY, FIELD_KEY})


class OutboundBlocked(Exception):
    pass


class PolicyConfig(BaseModel):
    version: int
    matrix: dict[DataLabel, list[TrustTier]]
    private_disallowed_action: Literal["redact", "block"] = "redact"
    scanner_secret_action: Literal["redact", "block"] = "redact"
    fields: dict[str, DataLabel] = Field(default_factory=dict)

    def allowed(self, label: DataLabel, tier: TrustTier) -> bool:
        return tier in self.matrix.get(label, [])


@dataclass
class RenderedMessages:
    messages: list[BaseMessage]
    system_message: SystemMessage | None
    redactions: Counter[str] = field(default_factory=Counter)

    @property
    def prompt_chars(self) -> int:
        total = len(text(self.system_message.content)) if self.system_message else 0
        return total + sum(len(text(m.content)) for m in self.messages)

    def redaction_summary(self) -> list[str]:
        return [f"{k}×{v}" for k, v in sorted(self.redactions.items())]


def text(content: str | list[Any]) -> str:
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block) for block in content
    )


@dataclass
class RenderedTexts:
    texts: list[str]
    redactions: Counter[str] = field(default_factory=Counter)

    def redaction_summary(self) -> list[str]:
        return [f"{k}×{v}" for k, v in sorted(self.redactions.items())]


class OutboundPolicy:
    def __init__(self, config: PolicyConfig) -> None:
        if config.matrix.get(DataLabel.SECRET):
            raise ValueError("Invalid policy: 'secret' label must never be allowed to any tier")
        self.config = config

    @classmethod
    def from_file(cls, path: Path) -> OutboundPolicy:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(PolicyConfig.model_validate(raw))

    def effective_label(self, label: DataLabel, field_name: str | None) -> DataLabel:
        configured = self.config.fields.get(field_name) if field_name else None
        if configured is None:
            return label
        return configured if SEVERITY[configured] > SEVERITY[label] else label

    def render_messages(
            self,
            messages: Sequence[BaseMessage],
            tier: TrustTier,
            *,
            system_message: SystemMessage | None = None,
    ) -> RenderedMessages:
        redactions: Counter[str] = Counter()
        rendered_system = (
            self.render(system_message, tier, redactions) if system_message is not None else None
        )
        out = [self.render(m, tier, redactions) for m in messages]
        return RenderedMessages(
            messages=out,
            system_message=cast("SystemMessage | None", rendered_system),
            redactions=redactions,
        )

    def render(
            self,
            message: BaseMessage,
            tier: TrustTier,
            redactions: Counter[str]
    ) -> BaseMessage:
        default_label, default_field = next(
            (v for cls, v in DEFAULT_LABELS.items() if isinstance(message, cls)),
            (DataLabel.TRIP_CONTEXT, None),
        )

        raw_label = message.additional_kwargs.get(LABEL_KEY)
        field_name = message.additional_kwargs.get(FIELD_KEY) or default_field

        try:
            label = DataLabel(raw_label) if raw_label else default_label
        except ValueError:
            label = DataLabel.SECRET

        label = self.effective_label(label, field_name)

        if label == DataLabel.SECRET:
            raise OutboundBlocked(
                f"Secret-labeled field ({field_name or 'unnamed'}) is never allowed in prompts"
            )

        update: dict[str, Any] = {
            "additional_kwargs": {
                k: v
                for k, v in message.additional_kwargs.items()
                if k not in POLICY_KEYS
            },
            "response_metadata": {},
        }

        if not self.config.allowed(label, tier):
            if label == DataLabel.PRIVATE and self.config.private_disallowed_action == "redact":
                redactions[f"label:{label.value}"] += 1
                update["content"] = f"[REDACTED:private:{field_name or 'field'}]"
                return message.model_copy(update=update)
            raise OutboundBlocked(f"Label '{label.value}' is not allowed for trust tier '{tier.value}'")

        if isinstance(message, SystemMessage):
            return message.model_copy(update=update)

        redact_private = not self.config.allowed(DataLabel.PRIVATE, tier)

        content = message.content
        if isinstance(content, str):
            result = scan(content, redact_private=redact_private)
            self.account(result, redactions, "prompt text")
            update["content"] = result.text
        else:
            blocks: list[Any] = []

            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    result = scan(block["text"], redact_private=redact_private)
                    self.account(result, redactions, "prompt text")
                    blocks.append({**block, "text": result.text})
                elif isinstance(block, str):
                    result = scan(block, redact_private=redact_private)
                    self.account(result, redactions, "prompt text")
                    blocks.append(result.text)
                else:
                    blocks.append(block)

            update["content"] = blocks

        if isinstance(message, AIMessage) and message.tool_calls:
            update["tool_calls"] = [
                {**call, "args": self.scan_value(call["args"], redact_private, redactions)}
                for call in message.tool_calls
            ]
        return message.model_copy(update=update)

    def scan_value(self, value: Any, redact_private: bool, redactions: Counter[str]) -> Any:
        if isinstance(value, str):
            result = scan(value, redact_private=redact_private)
            self.account(result, redactions, "prompt text")
            return result.text
        if isinstance(value, dict):
            return {k: self.scan_value(v, redact_private, redactions) for k, v in value.items()}
        if isinstance(value, list):
            return [self.scan_value(v, redact_private, redactions) for v in value]
        return value

    def account(self, result: ScanResult, redactions: Counter[str], where: str) -> None:
        if result.has_secret and self.config.scanner_secret_action == "block":
            raise OutboundBlocked(f"Sensitive secret detected in {where}: {sorted(result.secrets)}")
        redactions.update({f"secret:{k}": v for k, v in result.secrets.items()})
        redactions.update({f"private:{k}": v for k, v in result.personal.items()})
        if result.coarsened:
            redactions["gps_coarsened"] += result.coarsened

    def check_texts(self, texts: list[str], tier: TrustTier) -> RenderedTexts:
        redact_private = not self.config.allowed(DataLabel.PRIVATE, tier)
        redactions: Counter[str] = Counter()
        cleaned: list[str] = []
        for t in texts:
            result = scan(t, redact_private=redact_private)
            self.account(result, redactions, "embedding text")
            cleaned.append(result.text)

        return RenderedTexts(texts=cleaned, redactions=redactions)
