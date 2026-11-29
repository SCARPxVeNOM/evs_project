"""Week-ahead advice for a built system, from today's tank level and the forecast.

Rules, not machine learning: every action names the forecast figure that triggered
it, so the household can see why it is being told to do something and discount it
if the forecast turns out wrong. The forecast is a model, not a promise, and the
advice says so.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from app.core.forecast import DayForecast
from app.core.lifecycle import SystemSpec, step_day
from app.core.stochastic import HEAVY_RAIN_MM

#: Rain that is worth preparing the first-flush chamber for.
PREPARE_RAIN_MM = 5.0
#: Rain depth that meaningfully tops up a tank.
USEFUL_RAIN_MM = 10.0
#: A forecast spill below this is not worth an instruction.
MIN_SPILL_LITRES = 500.0
LOW_TANK_DAYS = 3.0
HEAVY_PROBABILITY_PCT = 40.0

ADVICE_NOTE = (
    "Advice follows the forecast, which is a model output and can be wrong by a day or "
    "by a factor of two in depth. Re-check before acting on anything costly."
)


@dataclass(frozen=True)
class Action:
    priority: str  # high | medium | info
    code: str
    message: str
    day: date | None = None

    def as_dict(self) -> dict:
        return {
            "priority": self.priority,
            "code": self.code,
            "message": self.message,
            "date": self.day.isoformat() if self.day else None,
        }


def days_of_supply(spec: SystemSpec, level_litres: float, start: date, horizon: int = 120) -> float:
    """Days the tank lasts with no rain at all, at the current month's demand."""
    level = level_litres
    for i in range(horizon):
        d = date.fromordinal(start.toordinal() + i)
        out = step_day(spec, level, 0.0, d.month)
        if out.supplied_litres < out.demand_litres - 1.0:
            shortfall = out.demand_litres - out.supplied_litres
            return i + (1.0 - shortfall / out.demand_litres) if out.demand_litres else float(i)
        level = out.level_litres
    return float(horizon)


def advise(
    spec: SystemSpec,
    level_litres: float,
    forecast: list[DayForecast],
    efficiency_scale: float = 1.0,
) -> dict:
    """Actions for the forecast horizon, with the tank level projected day by day."""
    if not forecast:
        raise ValueError("a forecast of at least one day is required")
    cap = spec.tank_capacity_litres
    level = min(max(level_litres, 0.0), cap) if cap > 0 else 0.0
    start = forecast[0].day

    projection = []
    spills: list[tuple[date, float, float]] = []  # day, spill litres, to_recharge litres
    inflow_total = 0.0
    for f in forecast:
        out = step_day(spec, level, f.rain_mm, f.day.month, efficiency_scale)
        inflow_total += max(out.level_litres - level + out.supplied_litres + out.spill_litres, 0.0)
        projection.append(
            {
                "date": f.day.isoformat(),
                "forecast_rain_mm": round(f.rain_mm, 1),
                "rain_probability_pct": f.probability_pct,
                "tank_level_litres": round(out.level_litres),
                "tank_level_pct": round(out.level_litres / cap * 100) if cap else 0,
                "overflow_litres": round(out.spill_litres),
            }
        )
        if out.spill_litres >= MIN_SPILL_LITRES:
            spills.append((f.day, out.spill_litres, out.to_recharge_litres))
        level = out.level_litres

    actions: list[Action] = []

    for f in forecast:
        if f.rain_mm >= HEAVY_RAIN_MM and (f.probability_pct is None or f.probability_pct >= HEAVY_PROBABILITY_PCT):
            actions.append(
                Action(
                    "high",
                    "heavy_rain",
                    f"Heavy rain forecast on {f.day:%d %b} ({f.rain_mm:.0f} mm). Before then clear "
                    "the gutters, the first-flush chamber and the recharge-pit inlet, and make sure "
                    "the tank overflow has a clear path to the pit or drain.",
                    f.day,
                )
            )
            break

    supply_days = days_of_supply(spec, level_litres if cap > 0 else 0.0, start) if cap > 0 else 0.0
    useful = [f for f in forecast if f.rain_mm >= USEFUL_RAIN_MM]
    if cap > 0 and supply_days < LOW_TANK_DAYS and not useful:
        actions.append(
            Action(
                "high",
                "low_tank",
                f"The tank holds about {supply_days:.1f} days of non-potable supply and no useful "
                f"rain (10 mm or more) is forecast in the next {len(forecast)} days. Cut "
                "non-essential use and arrange a tanker or the municipal supply as backup.",
            )
        )

    if cap > 0 and spills:
        day, litres, recharge = spills[0]
        total = sum(s[1] for s in spills)
        where = (
            "toward the recharge structure - check it is clear"
            if spec.recharge_enabled
            else "to the drain, since this design has no recharge structure"
        )
        actions.append(
            Action(
                "medium",
                "overflow_expected",
                f"The tank is forecast to fill by {day:%d %b}; about {total:,.0f} L would overflow "
                f"{where}. Using stored water on laundry or the garden beforehand makes room for it.",
                day,
            )
        )

    first_rain = next((f for f in forecast if f.rain_mm >= PREPARE_RAIN_MM), None)
    if first_rain is not None:
        actions.append(
            Action(
                "info",
                "prepare_first_flush",
                f"Rain of {first_rain.rain_mm:.0f} mm is forecast on {first_rain.day:%d %b}. Empty "
                "the first-flush chamber and check the filter beforehand so the first runoff is "
                "diverted properly.",
                first_rain.day,
            )
        )

    if not actions:
        actions.append(
            Action("info", "no_action", "No action needed this week. The tank and forecast are steady.")
        )

    order = {"high": 0, "medium": 1, "info": 2}
    actions.sort(key=lambda a: order[a.priority])
    return {
        "horizon_days": len(forecast),
        "tank_capacity_litres": round(cap),
        "tank_level_litres": round(level_litres),
        "days_of_supply_without_rain": round(supply_days, 1),
        "expected_roof_inflow_litres": round(inflow_total),
        "roof_efficiency_scale_applied": round(efficiency_scale, 3),
        "actions": [a.as_dict() for a in actions],
        "projection": projection,
        "note": ADVICE_NOTE,
    }
