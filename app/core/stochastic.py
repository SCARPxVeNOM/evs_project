"""Daily stochastic simulation: the risk behind the average.

The monthly water balance answers "what does the system deliver in an average
year?". A household deciding whether to build needs a different answer: "how often
does it fall short, and by how much?". That is a distribution, not a number.

This module produces it. Each simulated year is built in three steps.

1. **Analog year.** One of the 124 years in the IMD Bengaluru record
   (``data/raw/imd_bengaluru_monthly_1901_2025.csv``) is drawn at random. Its month
   by month rainfall, divided by the record's own mean for that month, gives a set
   of monthly ratios. Resampling real years keeps the real shape of a bad year -
   a collapsed September, a wet December - and the real year-to-year spread, instead
   of inventing a distribution. The ratios scale the hobli's own KSNDMC monthly
   normals, so the site's climate is preserved on average.
2. **Rain days.** Within each month, wet and dry days follow a two-state Markov
   chain, so rain arrives in spells rather than evenly. The number of wet days
   follows the hobli's rainy-day normal, scaled with the analog month. The spell
   persistence is fitted to 30 years of daily reanalysis rainfall at the 22 hobli
   centroids (``scripts/ingest_daily_rain.py``).
3. **Daily depths.** The month's total is split across its wet days with gamma
   weights (shape < 1). That gives many modest days and a few very heavy ones,
   which is what produces cloudbursts and what a monthly model cannot see.

The tank is then simulated day by day (first flush diverted per event, demand drawn
daily, spill only when the tank is full), across thousands of independent years,
vectorised over years so that 2,000 years take well under a second.

What this is not: it is a weather *generator*, not a forecast. Its totals and
rainy-day counts are the measured gauge values; its spell structure is fitted to daily
reanalysis (not a gauge record). Two things it does *not* match, and which the
parameters file records openly: its longest dry spell is shorter than the reanalysis's
(so unmet-days figures may be somewhat optimistic), and its storms are heavier than the
reanalysis's, which is expected because reanalysis smooths them. The monthly-versus-daily bias it reports is
therefore the model's own estimate of how much the monthly balance flatters a small
tank, not a measurement.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from app.config import DATA_DIR, param
from app.datasets import SiteContext

if TYPE_CHECKING:
    from app.core.lifecycle import SystemSpec

DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
DAYS_PER_YEAR = sum(DAYS_IN_MONTH)
MONTH_COLUMNS = ("Jan", "Feb", "Mar", "Apr", "May", "June", "July", "Aug", "Sept", "Oct", "Nov", "Dec")

DEFAULT_SEED = 42
DEFAULT_YEARS = 2000

def _fitted(key: str, default: float) -> float:
    """A generator setting from ``data/parameters.json`` (fitted by
    ``scripts/ingest_daily_rain.py``), or the documented default if absent."""
    try:
        return float(param("daily_generator", key))
    except KeyError:
        return default


#: Spell persistence of the wet/dry chain: the lag-1 autocorrelation of wet days.
#: Fitted so the generator reproduces the clustering of wet days in 30 years of daily
#: reanalysis rainfall. 0 is independent days.
WET_PERSISTENCE = _fitted("wet_persistence", 0.35)
#: Gamma shape for daily depths. Fixed at 1.0 (exponential: many modest days, a few
#: heavy), not fitted, because reanalysis cannot identify it - see the ingest script.
DEPTH_SHAPE = _fitted("depth_shape", 1.0)
#: The rainy-day normal counts days of 2.5 mm or more. The generator's wet days
#: include lighter ones, so it needs more of them for the 2.5 mm count to match the
#: gauge count. Fitted per the ingest script.
WET_DAY_INFLATION = _fitted("wet_day_inflation", 1.3)
#: Cap on an analog month's ratio, so that a month with a tiny normal (January,
#: 1.7 mm) cannot turn one stray shower into an absurd multiple.
MAX_MONTH_RATIO = 5.0
#: IMD "heavy rain" lower bound, mm in 24 h.
HEAVY_RAIN_MM = 64.5
#: Reliability levels reported as probabilities of being met or exceeded.
RELIABILITY_LEVELS = (0.5, 0.7, 0.9)


@lru_cache(maxsize=1)
def analog_ratios() -> np.ndarray:
    """Monthly rainfall ratios for every year of the IMD record, shape (years, 12).

    Each month is divided by that month's mean over the whole record (capped, then
    renormalised), so the mean ratio is 1 and the resampled climate matches the site normal on average.
    """
    path = DATA_DIR / "raw" / "imd_bengaluru_monthly_1901_2025.csv"
    rows: list[list[float]] = []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for rec in csv.DictReader(fh):
            try:
                rows.append([float(rec[col]) for col in MONTH_COLUMNS])
            except (KeyError, ValueError):
                continue
    if len(rows) < 30:
        raise RuntimeError(f"IMD record at {path} is too short to resample ({len(rows)} years)")
    data = np.asarray(rows, dtype=float)
    mean = data.mean(axis=0)
    mean[mean <= 0] = 1.0
    capped = np.minimum(data / mean, MAX_MONTH_RATIO)
    # Capping removes mass from low-rainfall months; renormalise so that every
    # month's mean ratio is exactly 1 and the site normals are preserved.
    capped_mean = capped.mean(axis=0)
    capped_mean[capped_mean <= 0] = 1.0
    return capped / capped_mean


def generate_rainfall(
    site: SiteContext,
    n_years: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Daily rainfall in mm, shape (n_years, 365), for ``n_years`` independent years."""
    ratios = analog_ratios()
    picks = rng.integers(0, ratios.shape[0], size=n_years)
    out = np.zeros((n_years, DAYS_PER_YEAR), dtype=float)

    start = 0
    for m, days in enumerate(DAYS_IN_MONTH):
        normal_mm = site.monthly_rainfall[m].rainfall_mm
        normal_days = site.monthly_rainfall[m].rainy_days
        ratio = ratios[picks, m]
        totals = normal_mm * ratio
        out[:, start : start + days] = _month_of_days(totals, normal_days, ratio, days, rng)
        start += days
    return out


def _month_of_days(
    totals: np.ndarray,
    normal_wet_days: float,
    ratio: np.ndarray,
    days: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Split each year's monthly total across the month's days, shape (n, days)."""
    n = totals.shape[0]
    # Wet days scale with, but less than proportionally to, the month's rain: a wet
    # month is mostly heavier rain, with some extra days.
    expected_wet = np.clip(normal_wet_days * WET_DAY_INFLATION * np.power(ratio, 0.6), 0.0, days)
    q = np.clip(expected_wet / days, 0.0, 1.0)

    # Two-state Markov chain with stationary wet probability q.
    p_wet_after_wet = q + WET_PERSISTENCE * (1.0 - q)
    p_wet_after_dry = q * (1.0 - WET_PERSISTENCE)
    wet = np.zeros((n, days), dtype=bool)
    state = rng.random(n) < q
    for d in range(days):
        wet[:, d] = state
        p = np.where(state, p_wet_after_wet, p_wet_after_dry)
        state = rng.random(n) < p

    # A month that has rain to deliver must have at least one wet day to take it.
    needs_day = (totals > 0) & ~wet.any(axis=1)
    if needs_day.any():
        wet[np.flatnonzero(needs_day), rng.integers(0, days, size=int(needs_day.sum()))] = True

    weights = rng.gamma(DEPTH_SHAPE, 1.0, size=(n, days)) * wet
    sums = weights.sum(axis=1, keepdims=True)
    sums[sums == 0] = 1.0
    return totals[:, None] * weights / sums


@dataclass(frozen=True)
class DailyRun:
    """Raw per-year outcomes of one simulation, each shaped (n_years,)."""

    reliability: np.ndarray
    supplied_litres: np.ndarray
    overflow_litres: np.ndarray
    overflow_days: np.ndarray
    unmet_days: np.ndarray
    longest_unmet_spell_days: np.ndarray
    max_day_rain_mm: np.ndarray
    recharge_bypass_litres: np.ndarray
    annual_rain_mm: np.ndarray
    tank_level: np.ndarray | None = None


def run_daily_balance(
    rain_mm: np.ndarray,
    *,
    roof_area_m2: float,
    roof_runoff_coeff: float,
    open_area_m2: float,
    open_runoff_coeff: float,
    demand_litres_by_month: list[float],
    tank_capacity_litres: float,
    recharge_enabled: bool,
    pit_daily_capacity_litres: float | None = None,
    efficiency_scale: float = 1.0,
    initial_storage_litres: float | np.ndarray = 0.0,
    return_levels: bool = False,
) -> DailyRun:
    """Simulate the tank day by day for every row of ``rain_mm``.

    Each row is an independent year starting from ``initial_storage_litres``.
    Callers wanting a settled start pass the end-of-warm-up level, which is what
    :func:`simulate_risk` does by running a warm-up year in front of every path.

    ``efficiency_scale`` multiplies the roof inflow. It is the single knob the
    self-calibration module fits to a household's own readings.
    """
    n, days = rain_mm.shape
    ff = float(param("system_losses", "first_flush_mm_per_event"))
    eff_storage = float(param("system_losses", "system_efficiency_storage")) * efficiency_scale
    eff_recharge = float(param("system_losses", "system_efficiency_recharge"))

    effective = np.maximum(rain_mm - ff, 0.0)
    roof_in = effective * roof_area_m2 * roof_runoff_coeff * eff_storage
    open_in = effective * open_area_m2 * open_runoff_coeff * eff_recharge

    demand_day = np.empty(days, dtype=float)
    start = 0
    for m, dim in enumerate(DAYS_IN_MONTH):
        demand_day[start : start + dim] = demand_litres_by_month[m] / dim
        start += dim

    cap = float(tank_capacity_litres)
    storage = np.broadcast_to(np.asarray(initial_storage_litres, dtype=float), (n,)).copy()
    supplied = np.zeros(n)
    overflow = np.zeros(n)
    overflow_days = np.zeros(n)
    unmet_days = np.zeros(n)
    spell = np.zeros(n)
    longest = np.zeros(n)
    bypass = np.zeros(n)
    levels = np.zeros((n, days)) if return_levels else None

    for d in range(days):
        if cap > 0:
            storage = storage + roof_in[:, d]
            draw = np.minimum(demand_day[d], storage)
            storage = storage - draw
            spill = np.maximum(storage - cap, 0.0)
            storage = np.minimum(storage, cap)
        else:
            draw = np.zeros(n)
            spill = roof_in[:, d]
        supplied += draw
        overflow += spill
        overflow_days += spill > 1.0
        short = (demand_day[d] - draw) > 1.0
        unmet_days += short
        spell = np.where(short, spell + 1.0, 0.0)
        longest = np.maximum(longest, spell)
        if recharge_enabled and pit_daily_capacity_litres is not None:
            to_pit = spill + open_in[:, d]
            bypass += np.maximum(to_pit - pit_daily_capacity_litres, 0.0)
        if levels is not None:
            levels[:, d] = storage

    total_demand = float(demand_day.sum())
    reliability = supplied / total_demand if total_demand > 0 else np.zeros(n)
    return DailyRun(
        reliability=reliability,
        supplied_litres=supplied,
        overflow_litres=overflow,
        overflow_days=overflow_days,
        unmet_days=unmet_days,
        longest_unmet_spell_days=longest,
        max_day_rain_mm=rain_mm.max(axis=1),
        recharge_bypass_litres=bypass,
        annual_rain_mm=rain_mm.sum(axis=1),
        tank_level=levels,
    )


def _pct(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q))


def simulate_risk(
    site: SiteContext,
    spec: "SystemSpec",
    monthly_reliability: float,
    n_years: int = DEFAULT_YEARS,
    seed: int = DEFAULT_SEED,
    efficiency_scale: float = 1.0,
) -> dict[str, Any]:
    """Run the stochastic daily simulation and summarise it as a risk report.

    ``monthly_reliability`` is the deterministic monthly model's answer for the same
    system, so that the report can state how far apart the two methods are.
    ``efficiency_scale`` is the fitted roof-delivery factor from calibration; 1.0
    is the design assumption.
    """
    if n_years < 50:
        raise ValueError("n_years must be at least 50 for percentiles to mean anything")

    rng = np.random.default_rng(seed)
    # One warm-up year in front of every path, discarded, so that a tank does not
    # start each reported year artificially empty.
    rain = generate_rainfall(site, n_years * 2, rng).reshape(n_years, 2 * DAYS_PER_YEAR)
    warm, report = rain[:, :DAYS_PER_YEAR], rain[:, DAYS_PER_YEAR:]

    tank_capacity_litres = spec.tank_capacity_litres
    recharge_enabled = spec.recharge_enabled
    pit_daily_capacity_litres = spec.pit_daily_capacity_litres
    common = dict(
        roof_area_m2=spec.roof_area_m2,
        roof_runoff_coeff=spec.roof_runoff_coeff,
        open_area_m2=spec.open_area_m2,
        open_runoff_coeff=spec.open_runoff_coeff,
        demand_litres_by_month=list(spec.demand_litres_by_month),
        tank_capacity_litres=tank_capacity_litres,
        recharge_enabled=recharge_enabled,
        pit_daily_capacity_litres=pit_daily_capacity_litres,
        efficiency_scale=efficiency_scale,
    )
    ff = float(param("system_losses", "first_flush_mm_per_event"))
    open_runoff_mean = float(
        np.maximum(report - ff, 0.0).sum(axis=1).mean()
        * spec.open_area_m2
        * spec.open_runoff_coeff
        * float(param("system_losses", "system_efficiency_recharge"))
    )
    warmup = run_daily_balance(warm, return_levels=True, **common)
    start_level = warmup.tank_level[:, -1]  # type: ignore[index]
    run = run_daily_balance(report, initial_storage_litres=start_level, **common)

    rel = run.reliability * 100.0
    guarantee_pct = _pct(rel, 10)  # met or exceeded in 90% of years
    daily_mean = float(rel.mean())

    probability = {
        f"reliability_at_least_{int(level * 100)}_pct": round(float((run.reliability >= level).mean()), 3)
        for level in RELIABILITY_LEVELS
    }
    return {
        "method": (
            "Stochastic daily simulation: analog years resampled from the IMD 1901-2025 "
            "record, Markov wet/dry spells fitted to 30 years of daily reanalysis rainfall, "
            "gamma-distributed daily depths, tank balanced daily. A weather generator, not a "
            "forecast; unmet-days figures may be somewhat optimistic because its dry spells "
            "are shorter than the reanalysis's."
        ),
        "seed": seed,
        "simulated_years": n_years,
        "reliability_pct": {
            "mean": round(daily_mean, 1),
            "p10": round(guarantee_pct, 1),
            "p50": round(_pct(rel, 50), 1),
            "p90": round(_pct(rel, 90), 1),
            "worst": round(float(rel.min()), 1),
        },
        "probability": probability,
        "guarantee": {
            "confidence_pct": 90,
            "reliability_pct": round(guarantee_pct, 1),
            "statement": (
                f"In 9 years out of 10 this design supplies at least {guarantee_pct:.0f}% of "
                f"your non-potable demand from rainwater; the average year supplies "
                f"{daily_mean:.0f}%."
                if tank_capacity_litres > 0
                else "No storage tank is part of this design, so no supply guarantee applies."
            ),
        },
        "monthly_model_reliability_pct": round(monthly_reliability * 100.0, 1),
        "monthly_model_bias_pct_points": round(monthly_reliability * 100.0 - daily_mean, 1),
        "tank": {
            "unmet_days_per_year_mean": round(float(run.unmet_days.mean()), 1),
            "unmet_days_per_year_p90": round(_pct(run.unmet_days, 90), 1),
            "longest_dry_supply_spell_days_p90": round(_pct(run.longest_unmet_spell_days, 90), 0),
            "overflow_days_per_year_mean": round(float(run.overflow_days.mean()), 1),
            "overflow_litres_per_year_mean": round(float(run.overflow_litres.mean())),
        },
        "cloudburst": {
            "heavy_rain_threshold_mm": HEAVY_RAIN_MM,
            "probability_of_heavy_rain_day_in_a_year": round(
                float((run.max_day_rain_mm >= HEAVY_RAIN_MM).mean()), 3
            ),
            "wettest_day_mm_p50": round(_pct(run.max_day_rain_mm, 50), 1),
            "wettest_day_mm_p90": round(_pct(run.max_day_rain_mm, 90), 1),
            "recharge_bypass_litres_per_year_mean": round(float(run.recharge_bypass_litres.mean())),
            "recharge_bypass_share_pct": (
                round(
                    float(
                        run.recharge_bypass_litres.mean()
                        / max(run.overflow_litres.mean() + open_runoff_mean, 1.0)
                        * 100.0
                    ),
                    1,
                )
                if recharge_enabled and pit_daily_capacity_litres is not None
                else None
            ),
        },
        "annual_rainfall_mm": {
            "p10": round(_pct(run.annual_rain_mm, 10)),
            "p50": round(_pct(run.annual_rain_mm, 50)),
            "p90": round(_pct(run.annual_rain_mm, 90)),
        },
    }
