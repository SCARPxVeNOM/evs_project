"""What a built system *is*, and how one day of rain moves its tank.

The design report is advice. Once a household builds, the system needs a compact,
storable description - :class:`SystemSpec` - that the advisor and the calibration
can both run against. They must agree on how a tank behaves, so the single-day
step lives here and nothing else re-implements it. A test pins it to the
vectorised simulator in :mod:`app.core.stochastic`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from app.config import param
from app.core.stochastic import DAYS_IN_MONTH


@dataclass(frozen=True)
class SystemSpec:
    """Physical description of one household system, as designed."""

    roof_area_m2: float
    roof_runoff_coeff: float
    open_area_m2: float
    open_runoff_coeff: float
    tank_capacity_litres: float
    demand_litres_by_month: tuple[float, ...]
    recharge_enabled: bool
    pit_daily_capacity_litres: float | None = None

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["demand_litres_by_month"] = list(self.demand_litres_by_month)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SystemSpec":
        return cls(
            roof_area_m2=float(data["roof_area_m2"]),
            roof_runoff_coeff=float(data["roof_runoff_coeff"]),
            open_area_m2=float(data["open_area_m2"]),
            open_runoff_coeff=float(data["open_runoff_coeff"]),
            tank_capacity_litres=float(data["tank_capacity_litres"]),
            demand_litres_by_month=tuple(float(v) for v in data["demand_litres_by_month"]),
            recharge_enabled=bool(data["recharge_enabled"]),
            pit_daily_capacity_litres=(
                None
                if data.get("pit_daily_capacity_litres") is None
                else float(data["pit_daily_capacity_litres"])
            ),
        )

    def daily_demand_litres(self, month: int) -> float:
        return self.demand_litres_by_month[month - 1] / DAYS_IN_MONTH[month - 1]


@dataclass(frozen=True)
class DayOutcome:
    level_litres: float
    supplied_litres: float
    demand_litres: float
    spill_litres: float
    to_recharge_litres: float


def step_day(
    spec: SystemSpec,
    level_litres: float,
    rain_mm: float,
    month: int,
    efficiency_scale: float = 1.0,
) -> DayOutcome:
    """Advance the tank by one day. Same rules as the vectorised simulator."""
    ff = float(param("system_losses", "first_flush_mm_per_event"))
    eff_storage = float(param("system_losses", "system_efficiency_storage")) * efficiency_scale
    eff_recharge = float(param("system_losses", "system_efficiency_recharge"))

    effective = max(rain_mm - ff, 0.0)
    roof_in = effective * spec.roof_area_m2 * spec.roof_runoff_coeff * eff_storage
    open_in = effective * spec.open_area_m2 * spec.open_runoff_coeff * eff_recharge
    demand = spec.daily_demand_litres(month)
    cap = spec.tank_capacity_litres

    if cap > 0:
        stored = level_litres + roof_in
        draw = min(demand, stored)
        stored -= draw
        spill = max(stored - cap, 0.0)
        stored = min(stored, cap)
    else:
        stored, draw, spill = 0.0, 0.0, roof_in
    return DayOutcome(
        level_litres=stored,
        supplied_litres=draw,
        demand_litres=demand,
        spill_litres=spill,
        to_recharge_litres=(spill + open_in) if spec.recharge_enabled else 0.0,
    )
