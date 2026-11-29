"""The daily weather generator against 30 years of daily rainfall.

These tests recompute the fit's statistics from the vendored archive and from the
generator, so a change that drifts either away from the other fails here. They
also pin the honesty of the documentation: the statistics the generator is *not*
fitted to must stay reported, with the direction of the gap.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from app.config import param
from app.datasets import site_context_for_hobli

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ingest_daily_rain.py"


@pytest.fixture(scope="module")
def ingest():
    spec = importlib.util.spec_from_file_location("ingest_daily_rain", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def archive(ingest):
    days, series = ingest.load_raw()
    return days, series, ingest.load_hoblis()


def test_the_archive_is_thirty_years_for_every_hobli(archive):
    days, series, hoblis = archive
    assert len(days) == 10958  # 1 Jan 1991 - 31 Dec 2020
    assert set(series) == {h["hobli"] for h in hoblis} and len(hoblis) == 22
    assert all(len(v) == len(days) and v.min() >= 0 for v in series.values())


def test_the_archive_is_not_taken_for_a_gauge(archive):
    """It drizzles too often, which is why only scale-free statistics are used."""
    days, series, hoblis = archive
    h = hoblis[0]
    rain = series[h["hobli"]]
    wet_days_per_year = (rain >= 2.5).sum() / 30
    assert wet_days_per_year > 1.3 * float(h["annual_rainy_days"])


def test_fitted_parameters_are_recorded_with_provenance():
    cfg = param("daily_generator")
    assert cfg["hoblis_fitted"] == 22
    assert "ERA5" in cfg["source"]
    assert 0.0 <= cfg["wet_persistence"] <= 0.9
    assert 0.5 <= cfg["depth_shape"] <= 3.0
    assert 1.0 <= cfg["wet_day_inflation"] <= 2.0
    assert "NOT taken" in cfg["_note"]


def test_the_generator_uses_the_fitted_parameters():
    from app.core import stochastic

    cfg = param("daily_generator")
    assert stochastic.WET_PERSISTENCE == cfg["wet_persistence"]
    assert stochastic.DEPTH_SHAPE == cfg["depth_shape"]
    assert stochastic.WET_DAY_INFLATION == cfg["wet_day_inflation"]


def test_generator_reproduces_the_archives_spell_structure(ingest, archive):
    """The two scored statistics, recomputed from scratch on a subset of hoblis."""
    days, series, hoblis = archive
    subset = hoblis[::3]
    targets = ingest.archive_targets(days, series, subset)["pooled"]
    sites = [site_context_for_hobli(h["hobli"]) for h in subset]
    cfg = param("daily_generator")
    achieved = ingest.generator_stats(
        sites, cfg["wet_persistence"], cfg["depth_shape"], cfg["wet_day_inflation"], years=200
    )
    for key, tolerance in cfg["tolerances"].items():
        assert abs(achieved[key] - targets[key]) <= tolerance, (
            f"{key}: generator {achieved[key]:.3f} vs archive {targets[key]:.3f}"
        )


def test_generator_keeps_the_gauge_rainy_day_count(ingest, archive):
    """Wet-day totals come from the gauges, not the archive."""
    days, series, hoblis = archive
    cfg = param("daily_generator")
    sites = [site_context_for_hobli(h["hobli"]) for h in hoblis[::4]]
    achieved = ingest.generator_stats(
        sites, cfg["wet_persistence"], cfg["depth_shape"], cfg["wet_day_inflation"], years=150
    )
    gauge = np.mean([s.annual_rainy_days for s in sites])
    assert achieved["wet_days_per_year"] == pytest.approx(gauge, rel=0.1)


def test_the_gaps_the_fit_does_not_close_stay_disclosed():
    """Dry spells shorter and storms heavier than reanalysis, stated in the file."""
    diag = param("daily_generator", "diagnostics_not_fitted")
    assert diag["longest_dry_spell_p50"]["generator"] < diag["longest_dry_spell_p50"]["archive"]
    assert diag["max_day_share_p90"]["generator"] > diag["max_day_share_p90"]["archive"]
    note = param("daily_generator", "diagnostics_note").lower()
    assert "optimistic" in note and "smooths" in note


def test_the_risk_report_discloses_the_optimistic_dry_spells(typical_report):
    assert "optimistic" in typical_report["risk_assessment"]["method"]
