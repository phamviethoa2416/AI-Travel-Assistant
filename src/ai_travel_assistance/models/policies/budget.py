from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Protocol

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import async_sessionmaker, AsyncSession

from ai_travel_assistance.db import month_start, utcnow, CostLedger
from ai_travel_assistance.models.contracts import Usage
from ai_travel_assistance.models.registry import ModelTarget

MTOK = Decimal(1_000_000)
Q6 = Decimal("0.000001")


class BudgetExceeded(Exception):
    def __init__(self, message: str, *, scope: str = "monthly") -> None:
        super().__init__(message)
        self.scope = scope


class UnpricedTarget(Exception):
    pass


@dataclass(frozen=True)
class LedgerEntry:
    kind: str
    target: str
    amount: Decimal
    currency: str
    model: str | None = None
    user_id: uuid.UUID | None = None
    run_id: uuid.UUID | None = None
    task_type: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    quantity: Decimal = Decimal("0")
    note: str | None = None
    occurred_at: datetime | None = None


class Ledger(Protocol):
    async def month_total(self, currency: str, now: datetime | None = None) -> Decimal: ...

    async def record(self, entry: LedgerEntry) -> None: ...


def next_month_start(start: datetime) -> datetime:
    if start.month == 12:
        return start.replace(year=start.year + 1, month=1)
    return start.replace(month=start.month + 1)


class InMemoryLedger:
    def __init__(self) -> None:
        self.entries: list[LedgerEntry] = []

    async def month_total(self, currency: str, now: datetime | None = None) -> Decimal:
        start = month_start(now)
        end = next_month_start(start)

        return sum((e.amount for e in self.entries if
                    e.currency == currency and e.occurred_at is not None and start <= e.occurred_at < end),
                   Decimal("0"))

    async def record(self, entry: LedgerEntry) -> None:
        stamped = entry if entry.occurred_at is not None else replace(entry, occurred_at=utcnow())
        self.entries.append(stamped)


class SqlLedger:
    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession]) -> None:
        self.sessionmaker = sessionmaker

    async def month_total(self, currency: str, now: datetime | None = None) -> Decimal:
        start = month_start(now)
        end = next_month_start(start)

        async with self.sessionmaker() as session:
            total = await session.scalar(
                select(func.coalesce(func.sum(CostLedger.amount), 0)).where(
                    CostLedger.currency == currency,
                    CostLedger.occurred_at >= start,
                    CostLedger.occurred_at < end,
                )
            )

        return total if isinstance(total, Decimal) else Decimal(str(total or 0))

    async def record(self, entry: LedgerEntry) -> None:
        async with self.sessionmaker() as session:
            row = CostLedger(
                type=entry.kind,
                target=entry.target,
                model=entry.model,
                user_id=entry.user_id,
                run_id=entry.run_id,
                task_type=entry.task_type,
                input_tokens=entry.input_tokens,
                output_tokens=entry.output_tokens,
                quantity=entry.quantity,
                amount=entry.amount,
                currency=entry.currency,
                note=entry.note,
            )
            if entry.occurred_at is not None:
                row.occurred_at = entry.occurred_at
            session.add(row)
            await session.commit()


def token_cost(target: ModelTarget, usage: Usage) -> Decimal:
    if target.cost_model != "per_token" or target.pricing is None:
        return Decimal("0")
    p = target.pricing
    cost = (
                   Decimal(usage.input_tokens) * p.input_per_mtok
                   + Decimal(usage.output_tokens) * p.output_per_mtok
           ) / MTOK
    return cost.quantize(Q6, rounding=ROUND_HALF_UP)


def estimate_cost(target: ModelTarget, prompt_chars: int, max_output_tokens: int) -> Decimal:
    return token_cost(
        target,
        Usage(
            input_tokens=prompt_chars // 3 + 1,
            output_tokens=max_output_tokens,
        )
    )


class BudgetGuard:
    def __init__(
            self,
            ledger: Ledger,
            *,
            currency: str,
            soft_cap: Decimal,
            hard_cap: Decimal,
            per_request_max: Decimal,
    ) -> None:
        if soft_cap < 0 or hard_cap < 0:
            raise ValueError("Budget caps must be non-negative")
        if soft_cap > hard_cap:
            raise ValueError("Soft caps must be less than or equal to hard cap")
        if per_request_max <= 0:
            raise ValueError("per_request_max must be positive")
        self.ledger = ledger
        self.currency = currency.upper()
        self.soft_cap = soft_cap
        self.hard_cap = hard_cap
        self.per_request_max = per_request_max
        self._lock = asyncio.Lock()
        self._in_flight: Decimal = Decimal("0")

    async def check(self, target: ModelTarget, estimate: Decimal) -> bool:
        if target.cost_model == "per_token" and target.pricing is None:
            raise UnpricedTarget(
                f"Target '{target.name}' has no pricing configured; add pricing in models"
            )
        if target.pricing is not None and target.pricing.currency.upper() != self.currency:
            raise UnpricedTarget(
                f"Target '{target.name}' uses currency '{target.pricing.currency}', "
                f"expected '{self.currency}'"
            )

        if estimate < 0:
            raise ValueError("Estimate must be non-negative")
        if estimate > self.per_request_max:
            raise BudgetExceeded(
                f"Estimated {estimate} {self.currency} exceeds per-request max {self.per_request_max}",
                scope="request",
            )

        spent = await self.ledger.month_total(self.currency) + self._in_flight
        if spent + estimate > self.hard_cap:
            raise BudgetExceeded(
                f"Spent/reserved {spent} {self.currency}; adding {estimate} would exceed "
                f"monthly hard cap {self.hard_cap}"
            )
        return spent + estimate > self.soft_cap

    @asynccontextmanager
    async def hold(self, target: ModelTarget, estimate: Decimal) -> AsyncIterator[bool]:
        async with self._lock:
            soft_warning = await self.check(target, estimate)
            self._in_flight += estimate
        try:
            yield soft_warning
        finally:
            async with self._lock:
                self._in_flight = max(Decimal("0"), self._in_flight - estimate)
