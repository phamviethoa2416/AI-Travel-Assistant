from __future__ import annotations

from typing import Any

import anthropic
import openai
from langchain_anthropic import ChatAnthropic
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import SecretStr

from ai_travel_assistance.models.registry import ModelTarget

NO_KEY = "EMPTY"


def build_chat_model(
        target: ModelTarget,
        max_output_tokens: int,
        temperature: float | None = 0.0,
) -> BaseChatModel:
    match target.type:
        case "openai_compatible":
            extra_body: dict[str, Any] = dict(target.extra_body)
            kwargs: dict[str, Any] = {}

            if target.max_tokens_param == "max_tokens":
                extra_body["max_tokens"] = max_output_tokens
            else:
                kwargs["max_tokens"] = max_output_tokens

            if target.supports_temperature and temperature is not None:
                kwargs["temperature"] = temperature

            return ChatOpenAI(
                model=target.model,
                base_url=target.base_url,
                api_key=SecretStr(target.api_key() or NO_KEY),
                timeout=openai.Timeout(target.timeout, connect=target.connect_timeout),
                max_retries=target.max_retries,
                streaming=target.stream,
                stream_usage=target.supports_stream_usage,
                extra_body=extra_body or None,
                **kwargs,
            )

        case "anthropic":
            anthropic_kwargs: dict[str, Any] = {}

            if target.supports_temperature and temperature is not None:
                anthropic_kwargs["temperature"] = temperature

            return ChatAnthropic(  # type: ignore[call-arg]
                model=target.model,
                base_url=target.base_url,
                api_key=SecretStr(target.api_key() or ""),
                max_tokens=max_output_tokens,
                default_request_timeout=anthropic.Timeout(target.timeout, connect=target.connect_timeout),
                max_retries=target.max_retries,
                streaming=target.stream,
                stream_usage=target.supports_stream_usage,
                **anthropic_kwargs,
            )

        case _:
            raise ValueError(f"Unsupported provider type: {target.type}")


def build_embeddings(target: ModelTarget) -> Embeddings:
    if target.type != "openai_compatible":
        raise ValueError(f"Target '{target.name}' cannot serve embeddings (type={target.type})")

    return OpenAIEmbeddings(
        model=target.model,
        base_url=target.base_url,
        api_key=SecretStr(target.api_key() or NO_KEY),
        timeout=openai.Timeout(target.timeout, connect=target.connect_timeout),
        max_retries=target.max_retries,
        check_embedding_ctx_length=False,
    )
