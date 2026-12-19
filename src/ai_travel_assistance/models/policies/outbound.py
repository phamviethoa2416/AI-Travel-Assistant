from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from ai_travel_assistance.models.contracts import DataLabel, TrustTier, PromptMessage, ChatMessage
from ai_travel_assistance.models.policies.scanner import scan

SEVERITY: dict[DataLabel, int] = {
    DataLabel.PUBLIC: 0,
    DataLabel.PRIVATE: 1,
    DataLabel.SECRET: 2,
    DataLabel.TRIP_CONTEXT: 3
}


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
class RenderedPrompt:
    messages: list[ChatMessage]
    redactions: Counter[str] = field(default_factory=Counter)

    def redaction_summary(self) -> list[str]:
        return [f"{k}×{v}" for k, v in sorted(self.redactions.items())]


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

    def render(self, messages: list[PromptMessage], tier: TrustTier) -> RenderedPrompt:
        out: list[ChatMessage] = []
        redactions: Counter[str] = Counter()
        redact_private = not self.config.allowed(DataLabel.PRIVATE, tier)

        for msg in messages:
            chunks: list[str] = []
            for part in msg.parts:
                label = self.effective_label(part.label, part.field)
                if label == DataLabel.SECRET:
                    raise OutboundBlocked(
                        f"Secret-labeled field ({part.field or 'unnamed'}) is never allowed in prompts"
                    )
                if not self.config.allowed(label, tier):
                    if label == DataLabel.PRIVATE and self.config.private_disallowed_action == "redact":
                        chunks.append(f"[REDACTED:private:{part.field or 'field'}]")
                        redactions[f"label:{label.value}"] += 1
                        continue
                    raise OutboundBlocked(
                        f"Label '{label.value}' is not allowed for trust tier '{tier.value}'"
                    )
                chunks.append(part.text)

            joined = "\n".join(chunks)
            if msg.role == "system":
                out.append(ChatMessage(role=msg.role, content=joined))
                continue

            result = scan(joined, redact_private=redact_private)
            if result.has_secret and self.config.scanner_secret_action == "block":
                raise OutboundBlocked(
                    f"Sensitive secret detected in prompt text: {sorted(result.secrets)}"
                )
            redactions.update({f"secret:{k}": v for k, v in result.secrets.items()})
            redactions.update({f"private:{k}": v for k, v in result.personal.items()})
            if result.coarsened:
                redactions["gps_coarsened"] += result.coarsened
            out.append(ChatMessage(role=msg.role, content=result.text))

        return RenderedPrompt(messages=out, redactions=redactions)

    def check_texts(self, texts: list[str], tier: TrustTier) -> RenderedTexts:
        redact_private = not self.config.allowed(DataLabel.PRIVATE, tier)
        cleaned: list[str] = []
        redactions: Counter[str] = Counter()

        for text in texts:
            result = scan(text, redact_private=redact_private)
            if result.has_secret and self.config.scanner_secret_action == "block":
                raise OutboundBlocked(
                    f"Sensitive secret detected in embedding text: {sorted(result.secrets)}"
                )
            redactions.update({f"secret:{k}": v for k, v in result.secrets.items()})
            redactions.update({f"private:{k}": v for k, v in result.personal.items()})
            if result.coarsened:
                redactions["gps_coarsened"] += result.coarsened
            cleaned.append(result.text)

        return RenderedTexts(texts=cleaned, redactions=redactions)
