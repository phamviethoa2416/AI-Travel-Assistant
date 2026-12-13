from __future__ import annotations

from decimal import Decimal

from fastapi import APIRouter
from sqlalchemy import select, func

from ai_travel_assistance.api.deps import AdminUser, SessionDep, SettingsDep
from ai_travel_assistance.api.models import CostSummary
from ai_travel_assistance.db import month_start
from ai_travel_assistance.db.models import CostLedger

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/costs/summary", response_model=CostSummary)
async def cost_summary(
        _: AdminUser,
        session: SessionDep,
        settings: SettingsDep,
) -> CostSummary:
    rows = await session.execute(
        select(CostLedger.type, func.sum(CostLedger.amount))
        .where(
            CostLedger.currency == settings.budget_currency,
            CostLedger.occurred_at >= month_start(),
        )
        .group_by(CostLedger.type)
    )
    by_type = {
        cost_type: (total if isinstance(total, Decimal) else Decimal(str(total or 0)))
        for cost_type, total in rows.all()
    }

    return CostSummary(
        currency=settings.budget_currency,
        month_to_date=sum(by_type.values(), Decimal("0")),
        soft_cap=settings.budget_monthly_soft_cap,
        hard_cap=settings.budget_monthly_hard_cap,
        by_type=by_type,
    )
