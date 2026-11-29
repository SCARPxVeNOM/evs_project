"""The stochastic daily simulation and the risk report built on it."""

from __future__ import annotations

import numpy as np
import pytest

from app.core.engine import HouseholdInputs, recommend
from app.core.stochastic import (
    DAYS_PER_YEAR,
    analog_ratios,
    generate_rainfall,
    run_daily_balance,
)


def test_the_resampled_record_is_a_real_century_with_unit_mean():
    ratios = analog_ratios()
    assert ratios.shape[1] == 12 and ratios.shape[0] >= 100
    assert np.allclose(ratios.mean(axis=0), 1.0)


def test_generated_rain_preserves_the_site_climate(jayanagar):
    rain = generate_rainfall(jayanagar, 1500, np.random.default_rng(7))
    assert rain.shape == (1500, DAYS_PER_YEAR)
    assert rain.min() >= 0
    assert rain.sum(axis=1).mean() == pytest.approx(jayanagar.annual_rainfall_mm, rel=0.06)
    wet_days = (rain >= 2.5).sum(axis=1).mean()
    assert wet_days == pytest.approx(jayanagar.annual_rainy_days, rel=0.15)


def test_generation_is_reproducible_for_a_seed(jayanagar):
    a = generate_rainfall(jayanagar, 20, np.random.default_rng(3))
    b = generate_rainfall(jayanagar, 20, np.random.default_rng(3))
    assert np.array_equal(a, b)


def test_a_dry_spell_year_exists_in_the_distribution(jayanagar):
    totals = generate_rainfall(jayanagar, 1500, np.random.default_rng(5)).sum(axis=1)
    assert np.percentile(totals, 5) < 0.75 * jayanagar.annual_rainfall_mm


def test_the_daily_tank_conserves_water():
    rain = np.full((1, DAYS_PER_YEAR), 5.0)
    run = run_daily_balance(
        rain,
        roof_area_m2=100,
        roof_runoff_coeff=0.8,
        open_area_m2=0,
        open_runoff_coeff=0.5,
        demand_litres_by_month=[3000.0] * 12,
        tank_capacity_litres=5000,
        recharge_enabled=False,
        return_levels=True,
    )
    inflow = (5.0 - 1.0) * 100 * 0.8 * 0.9 * DAYS_PER_YEAR
    end_level = run.tank_level[0, -1]
    assert run.supplied_litres[0] + run.overflow_litres[0] + end_level == pytest.approx(inflow, rel=1e-6)


def test_no_tank_supplies_nothing_and_everything_runs_off():
    rain = np.full((2, DAYS_PER_YEAR), 4.0)
    run = run_daily_balance(
        rain,
        roof_area_m2=50,
        roof_runoff_coeff=0.8,
        open_area_m2=0,
        open_runoff_coeff=0.5,
        demand_litres_by_month=[1000.0] * 12,
        tank_capacity_litres=0,
        recharge_enabled=True,
    )
    assert run.supplied_litres.sum() == 0
    assert run.overflow_litres[0] > 0


def test_a_bigger_tank_never_supplies_less(jayanagar):
    rain = generate_rainfall(jayanagar, 200, np.random.default_rng(11))
    common = dict(
        roof_area_m2=111, roof_runoff_coeff=0.85, open_area_m2=0, open_runoff_coeff=0.5,
        demand_litres_by_month=[9000.0] * 12, recharge_enabled=False,
    )
    small = run_daily_balance(rain, tank_capacity_litres=2000, **common)
    large = run_daily_balance(rain, tank_capacity_litres=20000, **common)
    assert np.all(large.supplied_litres >= small.supplied_litres - 1e-6)


def test_the_report_carries_an_ordered_guarantee(typical_report):
    risk = typical_report["risk_assessment"]
    rel = risk["reliability_pct"]
    assert rel["worst"] <= rel["p10"] <= rel["p50"] <= rel["p90"]
    assert risk["guarantee"]["reliability_pct"] == rel["p10"]
    assert risk["guarantee"]["statement"] in typical_report["summary"]
    assert risk["simulated_years"] >= 1000


def test_the_daily_model_is_less_flattering_than_the_monthly_one(typical_report):
    """The documented limitation: a monthly step flatters a small tank."""
    assert typical_report["risk_assessment"]["monthly_model_bias_pct_points"] > 0


def test_probabilities_fall_as_the_bar_rises(typical_report):
    p = typical_report["risk_assessment"]["probability"]
    assert p["reliability_at_least_50_pct"] >= p["reliability_at_least_70_pct"] >= p["reliability_at_least_90_pct"]


def test_the_report_is_deterministic(jayanagar, typical_inputs):
    a = recommend(jayanagar, typical_inputs)["risk_assessment"]
    b = recommend(jayanagar, typical_inputs)["risk_assessment"]
    assert a == b


def test_no_tank_design_makes_no_supply_promise(jayanagar):
    tiny = HouseholdInputs(roof_area_m2=8.0, household_size=4, plot_area_m2=60, engine="rules")
    risk = recommend(jayanagar, tiny)["risk_assessment"]
    assert risk["reliability_pct"]["mean"] == 0
