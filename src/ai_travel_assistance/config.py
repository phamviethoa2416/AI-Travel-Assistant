from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, PostgresDsn, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TRAVEL_ASSISTANCE_",
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["development", "testing", "production"] = Field(
        default="development",
        description="Application environment",
    )

    database_url: PostgresDsn = Field(
        default=PostgresDsn("postgresql+asyncpg://postgres:postgres@localhost:5432/travel_assistance"),
        description="Database URL",
    )

    session_cookie_name: str = "travel_assistance_session"
    session_ttl_hours: int = Field(default=24 * 7, gt=0)
    session_cookie_secure: bool | None = None
    login_max_attempts: int = Field(default=5, ge=1)
    login_window_seconds: int = Field(default=60 * 5, ge=1)

    models_config: Path = REPO_ROOT / "configs" / "models.yaml"
    routing_config: Path = REPO_ROOT / "configs" / "routing.yaml"
    policy_config: Path = REPO_ROOT / "configs" / "policy.yaml"

    gateway_enabled: bool = Field(
        default=True,
        description="Build the model gateway/agent at startup (requires models/routing/policy configs)",
    )
    checkpointer_setup: bool = Field(
        default=True,
        description="Create/upgrade LangGraph checkpoint tables at startup",
    )
    checkpointer_pool_size: int = Field(default=5, ge=1)
    history_limit: int = Field(default=50, ge=2, description="Max messages sent to the model per call")
    model_call_limit: int = Field(default=10, ge=1, description="Max model calls per agent run")

    budget_currency: str = Field(default="USD", min_length=3, max_length=3)
    budget_monthly_soft_cap: Decimal = Field(default=Decimal("40"), ge=0)
    budget_monthly_hard_cap: Decimal = Field(default=Decimal("60"), ge=0)
    budget_per_request_max: Decimal = Field(default=Decimal("0.50"), gt=0)

    @property
    def checkpointer_connection_info(self) -> str:
        url = str(self.database_url)
        scheme, sep, rest = url.partition("://")
        return f"postgresql://{rest}" if sep and scheme.startswith("postgresql") else url

    @property
    def cookie_secure(self) -> bool:
        return bool(self.session_cookie_secure)

    @model_validator(mode="after")
    def validate_config_consistency(self) -> Settings:
        self.budget_currency = self.budget_currency.upper()

        if self.session_cookie_secure is None:
            self.session_cookie_secure = self.env == "production"

        if self.env == "production":
            for host in self.database_url.hosts():
                if (
                        host.get("username") == "postgres"
                        and host.get("password") == "postgres"
                ):
                    raise ValueError(
                        "Default database credentials are not allowed."
                    )

            if not self.cookie_secure:
                raise ValueError(
                    "Secure session cookies are required in production."
                )

        if self.budget_monthly_soft_cap > self.budget_monthly_hard_cap:
            raise ValueError("budget_monthly_soft_cap cannot exceed budget_monthly_hard_cap.")

        for field_name in ("models_config", "routing_config", "policy_config"):
            path = getattr(self, field_name)
            if not path.is_absolute():
                setattr(self, field_name, (REPO_ROOT / path).resolve())

        return self

    def validate_gateway_configs(self) -> None:
        missing = [
            f"{name}={getattr(self, name)}"
            for name in ("models_config", "routing_config", "policy_config")
            if not getattr(self, name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "Missing required gateway configuration files: " + ", ".join(missing)
            )


@lru_cache
def get_settings() -> Settings:
    return Settings()
