"""Calibration, the advisor and the registered-system API.

Weather is always injected: nothing here touches the network.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from app.core import advisor, calibration
from app.core.forecast import DayForecast, WeatherUnavailable, fetch_archive_rain, fetch_forecast
from app.core.lifecycle import SystemSpec, step_day
from app.core.stochastic import DAYS_PER_YEAR, run_daily_balance

SPEC = SystemSpec(
    roof_area_m2=100.0,
    roof_runoff_coeff=0.85,
    open_area_m2=0.0,
    open_runoff_coeff=0.5,
    tank_capacity_litres=10000.0,
    demand_litres_by_month=(6000.0,) * 12,
    recharge_enabled=True,
    pit_daily_capacity_litres=5000.0,
)


# ------------------------------------------------------------------ step_day


def test_scalar_step_matches_the_vectorised_simulator():
    rng = np.random.default_rng(9)
    rain = rng.gamma(0.5, 8.0, size=(1, DAYS_PER_YEAR)) * (rng.random((1, DAYS_PER_YEAR)) < 0.3)
    run = run_daily_balance(
        rain,
        roof_area_m2=SPEC.roof_area_m2,
        roof_runoff_coeff=SPEC.roof_runoff_coeff,
        open_area_m2=0,
        open_runoff_coeff=0.5,
        demand_litres_by_month=list(SPEC.demand_litres_by_month),
        tank_capacity_litres=SPEC.tank_capacity_litres,
        recharge_enabled=True,
        return_levels=True,
    )
    level, supplied, spilled = 0.0, 0.0, 0.0
    month_ends = np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    for d in range(DAYS_PER_YEAR):
        month = int(np.searchsorted(month_ends, d, side="right")) + 1
        out = step_day(SPEC, level, float(rain[0, d]), month)
        level, supplied, spilled = out.level_litres, supplied + out.supplied_litres, spilled + out.spill_litres
    assert supplied == pytest.approx(run.supplied_litres[0], rel=1e-9)
    assert spilled == pytest.approx(run.overflow_litres[0], rel=1e-9)
    assert level == pytest.approx(run.tank_level[0, -1], rel=1e-9)


def test_spec_round_trips_through_a_dict():
    assert SystemSpec.from_dict(SPEC.as_dict()) == SPEC


# ---------------------------------------------------------------- calibration


def _synthetic_readings(true_scale: float, start: date, days: int, every: int, seed: int):
    """Tank readings produced by a roof that delivers ``true_scale`` of the design."""
    rng = np.random.default_rng(seed)
    rain = {
        start + timedelta(days=i): float(rng.gamma(0.8, 12.0)) if rng.random() < 0.35 else 0.0
        for i in range(1, days + 1)
    }
    level, readings = 4000.0, [calibration.Reading(start, 4000.0)]
    for i in range(1, days + 1):
        d = start + timedelta(days=i)
        level = step_day(SPEC, level, rain[d], d.month, true_scale).level_litres
        if i % every == 0:
            readings.append(calibration.Reading(d, level))
    return readings, rain


@pytest.mark.parametrize("true_scale", [0.6, 1.0, 1.25])
def test_calibration_recovers_the_roofs_true_delivery(true_scale):
    readings, rain = _synthetic_readings(true_scale, date(2025, 6, 1), 150, 10, seed=4)
    result = calibration.fit_efficiency(SPEC, readings, rain)
    assert result.status == "fitted"
    assert result.scale == pytest.approx(true_scale, abs=0.12)
    assert result.credible_low <= result.scale <= result.credible_high
    assert result.rmse_litres_fitted <= result.rmse_litres_design + 1e-6


def test_calibration_with_no_usable_readings_keeps_the_design_value():
    result = calibration.fit_efficiency(SPEC, [calibration.Reading(date(2025, 6, 1), 3000.0)], {})
    assert result.status == "insufficient_data"
    assert result.scale == 1.0
    assert result.confidence == "none"


def test_dry_intervals_say_nothing_about_the_roof():
    a, b = date(2025, 2, 1), date(2025, 2, 20)
    rain = {a + timedelta(days=i): 0.0 for i in range(1, 20)}
    result = calibration.fit_efficiency(
        SPEC, [calibration.Reading(a, 5000.0), calibration.Reading(b, 2000.0)], rain
    )
    assert result.status == "insufficient_data"


def test_an_interval_with_missing_weather_is_skipped_not_guessed():
    a, b = date(2025, 6, 1), date(2025, 6, 20)
    result = calibration.fit_efficiency(
        SPEC, [calibration.Reading(a, 1000.0), calibration.Reading(b, 6000.0)], {}
    )
    assert result.status == "insufficient_data"
    assert result.intervals_skipped == 1


def test_more_readings_tighten_the_interval():
    few, rain_few = _synthetic_readings(0.8, date(2025, 6, 1), 60, 20, seed=2)
    many, rain_many = _synthetic_readings(0.8, date(2025, 6, 1), 200, 7, seed=2)
    w_few = calibration.fit_efficiency(SPEC, few, rain_few)
    w_many = calibration.fit_efficiency(SPEC, many, rain_many)
    assert (w_many.credible_high - w_many.credible_low) <= (w_few.credible_high - w_few.credible_low)


def test_a_full_tank_is_not_blamed_on_the_roof():
    """A tank that read full cannot say how much extra water arrived."""
    a, b = date(2025, 8, 1), date(2025, 8, 10)
    rain = {a + timedelta(days=i): 30.0 for i in range(1, 10)}
    result = calibration.fit_efficiency(
        SPEC,
        [calibration.Reading(a, 9000.0), calibration.Reading(b, 10000.0)],
        rain,
    )
    # Nothing to learn that would pull k below the prior mean.
    assert result.scale >= 0.95 or result.status == "insufficient_data"


# -------------------------------------------------------------------- advisor


def _forecast(rains, start=date(2025, 7, 1), prob=90.0):
    return [DayForecast(start + timedelta(days=i), r, prob) for i, r in enumerate(rains)]


def test_a_heavy_rain_forecast_is_the_first_action():
    out = advisor.advise(SPEC, 3000, _forecast([0, 0, 80, 5, 0, 0, 0]))
    assert out["actions"][0]["code"] == "heavy_rain"
    assert out["actions"][0]["priority"] == "high"


def test_a_filling_tank_warns_of_overflow_and_names_the_destination():
    out = advisor.advise(SPEC, 9000, _forecast([0, 40, 40, 0, 0, 0, 0]))
    overflow = next(a for a in out["actions"] if a["code"] == "overflow_expected")
    assert "recharge" in overflow["message"]
    assert any(p["overflow_litres"] > 0 for p in out["projection"])


def test_overflow_without_recharge_says_it_goes_to_the_drain():
    no_pit = SystemSpec(**{**SPEC.as_dict(), "demand_litres_by_month": SPEC.demand_litres_by_month,
                           "recharge_enabled": False, "pit_daily_capacity_litres": None})
    out = advisor.advise(no_pit, 9500, _forecast([0, 60, 0, 0, 0, 0, 0]))
    overflow = next(a for a in out["actions"] if a["code"] == "overflow_expected")
    assert "drain" in overflow["message"]


def test_a_nearly_empty_tank_in_a_dry_week_is_urgent():
    out = advisor.advise(SPEC, 300, _forecast([0] * 7))
    assert out["actions"][0]["code"] == "low_tank"
    assert out["days_of_supply_without_rain"] < advisor.LOW_TANK_DAYS


def test_rain_that_will_refill_the_tank_suppresses_the_alarm():
    out = advisor.advise(SPEC, 300, _forecast([0, 0, 25, 0, 0, 0, 0]))
    assert all(a["code"] != "low_tank" for a in out["actions"])


def test_a_calm_week_says_so():
    out = advisor.advise(SPEC, 6000, _forecast([0] * 7))
    assert [a["code"] for a in out["actions"]] == ["no_action"]


def test_a_worse_roof_projects_a_lower_tank():
    f = _forecast([0, 30, 30, 0, 0, 0, 0])
    good = advisor.advise(SPEC, 1000, f, efficiency_scale=1.0)
    poor = advisor.advise(SPEC, 1000, f, efficiency_scale=0.5)
    assert poor["projection"][-1]["tank_level_litres"] < good["projection"][-1]["tank_level_litres"]


def test_days_of_supply_counts_down_at_the_daily_demand():
    assert advisor.days_of_supply(SPEC, 2000.0, date(2025, 7, 1)) == pytest.approx(2000.0 / (6000.0 / 31), abs=0.01)


def test_the_advice_always_carries_its_caveat():
    assert "forecast" in advisor.advise(SPEC, 5000, _forecast([0] * 3))["note"].lower()


# ------------------------------------------------------------- weather client


def test_forecast_parsing_and_rounded_coordinates():
    seen = {}

    def fake(url: str) -> dict:
        seen["url"] = url
        return {"daily": {"time": ["2025-07-01", "2025-07-02"],
                          "precipitation_sum": [3.2, None],
                          "precipitation_probability_max": [80, None]}}

    out = fetch_forecast(12.93519, 77.62451, days=2, fetch=fake)
    assert [f.rain_mm for f in out] == [3.2, 0.0]
    assert "latitude=12.94" in seen["url"] and "longitude=77.62" in seen["url"]
    assert "12.93519" not in seen["url"]


def test_malformed_weather_responses_are_refused():
    with pytest.raises(WeatherUnavailable):
        fetch_forecast(13.0, 77.6, fetch=lambda url: {"oops": 1})
    with pytest.raises(WeatherUnavailable):
        fetch_archive_rain(13.0, 77.6, date(2025, 1, 1), date(2025, 1, 5), fetch=lambda url: {})


# ------------------------------------------------------------------------ API


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("RWH_STATE_DIR", str(tmp_path))
    from fastapi.testclient import TestClient

    from app import api as api_module
    from app.main import app

    state = {"forecast": _forecast([0, 0, 40, 0, 0, 0, 0], start=date.today())}
    app.dependency_overrides[api_module.forecast_provider] = lambda: (lambda lat, lon, days=7: state["forecast"][:days])
    app.dependency_overrides[api_module.archive_provider] = lambda: (lambda lat, lon, start, end: state.get("archive", {}))
    with TestClient(app) as client:
        client.state = state
        yield client
    app.dependency_overrides.clear()


PAYLOAD = {
    "lat": 12.9352, "lon": 77.6245, "roof_area_m2": 111, "open_area_m2": 40,
    "household_size": 4, "water_source": "cauvery_and_borewell", "has_borewell": True,
    "plot_area_m2": 223, "engine": "rules", "label": "Home",
}


def _register(api):
    r = api.post("/api/systems", json=PAYLOAD)
    assert r.status_code == 201, r.text
    return r.json()["system"]["id"]


def test_register_returns_a_guarantee_and_stores_a_rounded_pin(api):
    r = api.post("/api/systems", json=PAYLOAD)
    body = r.json()
    assert body["guarantee"]["statement"]
    assert body["system"]["lat"] == 12.935 and body["system"]["spec"]["tank_capacity_litres"] > 0


def test_a_design_without_a_tank_cannot_be_registered(api):
    r = api.post("/api/systems", json={**PAYLOAD, "roof_area_m2": 8, "plot_area_m2": 60})
    assert r.status_code == 400


def test_unknown_system_is_404(api):
    assert api.get("/api/systems/nope").status_code == 404
    assert api.get("/api/systems/nope/advisory").status_code == 404


def test_readings_accept_percent_and_reject_impossible_levels(api):
    sid = _register(api)
    cap = api.get(f"/api/systems/{sid}").json()["spec"]["tank_capacity_litres"]
    ok = api.post(f"/api/systems/{sid}/readings", json={"date": "2025-01-05", "tank_level_pct": 50})
    assert ok.status_code == 201 and ok.json()["recorded"]["tank_level_litres"] == round(cap / 2)
    assert api.post(f"/api/systems/{sid}/readings", json={"date": "2025-01-06", "tank_level_litres": cap * 2}).status_code == 400
    assert api.post(f"/api/systems/{sid}/readings", json={"date": "2025-01-06"}).status_code == 422
    future = (date.today() + timedelta(days=3)).isoformat()
    assert api.post(f"/api/systems/{sid}/readings", json={"date": future, "tank_level_pct": 10}).status_code == 422


def test_advisory_needs_a_level_then_uses_the_latest_reading(api):
    sid = _register(api)
    assert api.get(f"/api/systems/{sid}/advisory").status_code == 400
    api.post(f"/api/systems/{sid}/readings", json={"date": "2025-01-05", "tank_level_pct": 95})
    out = api.get(f"/api/systems/{sid}/advisory").json()
    assert out["tank_level_source"].startswith("latest reading")
    assert out["actions"]
    assert out["forecast_source"]


def test_advisory_reports_a_dead_weather_service_as_503(api):
    from app import api as api_module
    from app.main import app

    def broken(lat, lon, days=7):
        raise WeatherUnavailable("down")

    app.dependency_overrides[api_module.forecast_provider] = lambda: broken
    sid = _register(api)
    r = api.get(f"/api/systems/{sid}/advisory?tank_level_litres=1000")
    assert r.status_code == 503


def test_calibration_end_to_end_updates_the_stored_scale(api):
    sid = _register(api)
    system = api.get(f"/api/systems/{sid}").json()
    spec = SystemSpec.from_dict(system["spec"])
    start = date.today() - timedelta(days=120)
    rng = np.random.default_rng(8)
    rain, level = {}, 0.0
    api.post(f"/api/systems/{sid}/readings", json={"date": start.isoformat(), "tank_level_litres": 0})
    for i in range(1, 121):
        d = start + timedelta(days=i)
        rain[d] = float(rng.gamma(0.8, 14.0)) if rng.random() < 0.4 else 0.0
        level = step_day(spec, level, rain[d], d.month, 0.6).level_litres
        if i % 8 == 0:
            api.post(f"/api/systems/{sid}/readings", json={"date": d.isoformat(), "tank_level_litres": level})
    api.state["archive"] = rain

    out = api.post(f"/api/systems/{sid}/calibrate").json()["calibration"]
    assert out["status"] == "fitted"
    assert out["roof_efficiency_scale"] == pytest.approx(0.6, abs=0.15)
    # A poorer roof means a weaker guarantee than the design promised.
    assert out["guarantee_after"]["reliability_pct"] < out["guarantee_before"]["reliability_pct"]
    assert api.get(f"/api/systems/{sid}").json()["efficiency_scale"] == pytest.approx(out["roof_efficiency_scale"])


def test_delete_forgets_the_system_and_its_readings(api):
    sid = _register(api)
    api.post(f"/api/systems/{sid}/readings", json={"date": "2025-01-05", "tank_level_pct": 10})
    assert api.delete(f"/api/systems/{sid}").status_code == 204
    assert api.get(f"/api/systems/{sid}").status_code == 404
