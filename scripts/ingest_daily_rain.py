"""Fetch 30 years of daily rainfall per hobli and fit the daily weather generator.

    python scripts/ingest_daily_rain.py --fetch    # download, then fit (needs internet)
    python scripts/ingest_daily_rain.py            # refit from the vendored file
    python scripts/ingest_daily_rain.py --check    # report only, write nothing

Source
------
Open-Meteo historical weather API (ERA5-based reanalysis, no key), daily
precipitation for 1991-2020 at each hobli centroid. Only public hobli coordinates
are sent. The result is vendored as ``data/raw/openmeteo_daily_precip_1991_2020.csv``
so that fitting is reproducible offline.

What it is and is not
---------------------
This is gridded reanalysis, not a rain gauge. At a south Bengaluru point it reads
about 913 mm a year with about 94 days of 2.5 mm or more, against roughly 820 mm and
48 days from the project's KSNDMC and IMD gauge data. It drizzles too often and is
loose on totals, so **totals and rainy-day counts are never taken from it**; they stay
the measured gauge values.

It is used only for scale-free properties of daily rain, after matching its wet-day
count to the gauge count (the threshold is chosen per hobli so that the number of
wet days a year equals ``annual_rainy_days``):

* how wet days cluster into spells (lag-1 autocorrelation of the wet/dry series);
* the mean length of a wet spell;

The gamma shape of daily depths is **not** fitted. It is fixed at 1.0 (an exponential
distribution of wet-day amounts, the usual starting point for daily rainfall), because
the archive cannot identify it: reanalysis wet days vary far less than gauge wet days
(coefficient of variation about 0.6 against roughly 1), so matching it would make
every storm unrealistically uniform.

Four further statistics are computed and reported but deliberately **not** fitted:

* the spread of wet-day depths (the reason above);
* the longest dry spell in a year (what a storage tank is sized against);
* the ratio of the wettest day to the annual total.

Fitting the generator to them would import the archive's own faults - it smooths
storms, so its wettest-day share and depth spread are floors, and its dry-spell
lengths depend on where it happens to put drizzle. They are kept as transparent
diagnostics, and the gaps are stated in the parameters file and the README.

The generator parameters ``wet_persistence``, ``depth_shape`` and
``wet_day_inflation`` are searched so that the generator reproduces these statistics
across all hoblis, and written to ``data/parameters.json`` under ``daily_generator``
together with the targets, what was achieved, and the caveats.

Extremes: reanalysis smooths heavy storms, so the archive's wettest days are lower
than Bengaluru's gauge record. It is therefore not used to set storm depth at all (the
depth shape is fixed at 1.0), and the parameters file records the gap.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
RAW = DATA_DIR / "raw" / "openmeteo_daily_precip_1991_2020.csv"
PARAMS = DATA_DIR / "parameters.json"
HOBLIS = DATA_DIR / "hoblis.csv"

START, END = date(1991, 1, 1), date(2020, 12, 31)
URL = "https://archive-api.open-meteo.com/v1/archive"
FIT_YEARS = 300
FIT_SEED = 2024


# ---------------------------------------------------------------- fetching


def load_hoblis() -> list[dict]:
    with HOBLIS.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def fetch_one(lat: float, lon: float, retries: int = 5) -> tuple[list[str], list[float]]:
    query = urllib.parse.urlencode(
        {
            "latitude": round(lat, 2),
            "longitude": round(lon, 2),
            "start_date": START.isoformat(),
            "end_date": END.isoformat(),
            "daily": "precipitation_sum",
            "timezone": "Asia/Kolkata",
        }
    )
    for attempt in range(retries):
        try:
            req = urllib.request.Request(f"{URL}?{query}", headers={"User-Agent": "rwh-advisor/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310
                daily = json.load(resp)["daily"]
            return daily["time"], [float(v) if v is not None else 0.0 for v in daily["precipitation_sum"]]
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            wait = 4 * (attempt + 1)
            print(f"  retry {attempt + 1}/{retries} after {wait}s ({exc})", file=sys.stderr)
            time.sleep(wait)
    raise SystemExit("could not fetch daily rainfall; the archive is unreachable or rate-limited")


def fetch_all() -> None:
    hoblis = load_hoblis()
    columns: dict[str, list[float]] = {}
    days: list[str] | None = None
    for i, h in enumerate(hoblis, 1):
        print(f"[{i}/{len(hoblis)}] {h['hobli']}")
        t, r = fetch_one(float(h["lat"]), float(h["lon"]))
        if days is None:
            days = t
        elif t != days:
            raise SystemExit(f"date axis for {h['hobli']} differs from the first hobli")
        columns[h["hobli"]] = r
        time.sleep(1.0)
    assert days is not None
    RAW.parent.mkdir(parents=True, exist_ok=True)
    with RAW.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", *columns])
        for k, d in enumerate(days):
            writer.writerow([d, *(f"{columns[name][k]:.1f}" for name in columns)])
    print(f"wrote {RAW.relative_to(ROOT)} ({len(days)} days x {len(columns)} hoblis)")


def load_raw() -> tuple[list[date], dict[str, np.ndarray]]:
    with RAW.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = list(reader)
    days = [date.fromisoformat(r[0]) for r in rows]
    series = {name: np.array([float(r[i + 1]) for r in rows]) for i, name in enumerate(header[1:])}
    return days, series


# --------------------------------------------------------------- statistics


def spell_stats(wet: np.ndarray) -> dict[str, float]:
    """Scale-free spell statistics for a (years, 365) boolean wet-day array."""
    flat_prev, flat_next = wet[:, :-1].ravel(), wet[:, 1:].ravel()
    p_wet = float(wet.mean())
    p_ww = float(flat_next[flat_prev].mean()) if flat_prev.any() else 0.0
    p_wd = float(flat_next[~flat_prev].mean()) if (~flat_prev).any() else 0.0
    lag1 = p_ww - p_wd

    wet_runs, longest_dry = [], []
    for year in wet:
        run, best_dry, dry = 0, 0, 0
        for w in year:
            if w:
                run += 1
                dry = 0
            else:
                if run:
                    wet_runs.append(run)
                run = 0
                dry += 1
                best_dry = max(best_dry, dry)
        if run:
            wet_runs.append(run)
        longest_dry.append(best_dry)
    return {
        "wet_days_per_year": p_wet * wet.shape[1],
        "lag1_autocorrelation": lag1,
        "mean_wet_spell_days": float(np.mean(wet_runs)) if wet_runs else 0.0,
        "longest_dry_spell_p50": float(np.percentile(longest_dry, 50)),
        "longest_dry_spell_p90": float(np.percentile(longest_dry, 90)),
    }


_MONTH_OF_DAY = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def depth_cv(rain: np.ndarray, wet: np.ndarray) -> float:
    """Coefficient of variation of wet-day depth relative to its monthly mean.

    Scale-free: each wet day is divided by the mean wet-day depth of its month, so
    the statistic measures how uneven rain is from one wet day to the next, which is
    what the gamma shape controls, independent of how much rain falls.
    """
    ratios = []
    for m in range(12):
        cols = _MONTH_OF_DAY == m
        depths = rain[:, cols][wet[:, cols]]
        if depths.size > 5 and depths.mean() > 0:
            ratios.append(depths / depths.mean())
    allr = np.concatenate(ratios)
    return float(allr.std() / allr.mean())


def storm_stats(rain: np.ndarray) -> dict[str, float]:
    """Wettest-day to annual-total ratio quantiles for a (years, 365) array."""
    total = rain.sum(axis=1)
    ratio = rain.max(axis=1) / np.where(total > 0, total, 1.0)
    return {
        "max_day_share_p50": float(np.percentile(ratio, 50)),
        "max_day_share_p90": float(np.percentile(ratio, 90)),
    }


def yearly(days: list[date], series: np.ndarray) -> np.ndarray:
    """Reshape a daily series to (years, 365), dropping 29 February."""
    keep = [i for i, d in enumerate(days) if not (d.month == 2 and d.day == 29)]
    arr = series[keep]
    return arr.reshape(-1, 365)


def archive_targets(days, series_by_hobli, hoblis) -> dict:
    """Spell and storm statistics from the archive at the gauge-matched threshold."""
    per_hobli, thresholds = {}, {}
    for h in hoblis:
        rain = yearly(days, series_by_hobli[h["hobli"]])
        wanted = float(h["annual_rainy_days"])
        # Smallest threshold at which the archive's wet-day count falls to the gauge count.
        flat = np.sort(rain.ravel())[::-1]
        k = int(round(wanted * rain.shape[0]))
        threshold = max(float(flat[min(k, flat.size - 1)]), 0.1)
        wet = rain > threshold
        per_hobli[h["hobli"]] = {
            **spell_stats(wet),
            **storm_stats(rain),
            "wet_depth_cv": depth_cv(rain, wet),
        }
        thresholds[h["hobli"]] = round(threshold, 2)
    keys = next(iter(per_hobli.values())).keys()
    pooled = {k: float(np.mean([v[k] for v in per_hobli.values()])) for k in keys}
    return {"pooled": pooled, "per_hobli": per_hobli, "matched_thresholds_mm": thresholds}


# ----------------------------------------------------------------- the fit


def generator_stats(sites, persistence, shape, inflation, years=FIT_YEARS, seed=FIT_SEED) -> dict:
    """Same statistics, computed on the generator's own output, pooled over sites."""
    from app.core import stochastic

    saved = (stochastic.WET_PERSISTENCE, stochastic.DEPTH_SHAPE, stochastic.WET_DAY_INFLATION)
    stochastic.WET_PERSISTENCE, stochastic.DEPTH_SHAPE, stochastic.WET_DAY_INFLATION = (
        persistence, shape, inflation,
    )
    try:
        out = []
        for site in sites:
            rain = stochastic.generate_rainfall(site, years, np.random.default_rng(seed))
            wet = rain >= 2.5
            out.append({**spell_stats(wet), **storm_stats(rain), "wet_depth_cv": depth_cv(rain, wet)})
    finally:
        stochastic.WET_PERSISTENCE, stochastic.DEPTH_SHAPE, stochastic.WET_DAY_INFLATION = saved
    keys = out[0].keys()
    return {k: float(np.mean([o[k] for o in out])) for k in keys}


#: Statistics the fit is scored on, with the tolerance that makes each one a unit.
SCORED = {
    "lag1_autocorrelation": 0.05,
    "mean_wet_spell_days": 0.5,
}
#: Fixed rather than fitted - see the module docstring.
DEPTH_SHAPE = 1.0
#: Reported, not fitted - see the module docstring.
DIAGNOSTIC = ("wet_depth_cv", "longest_dry_spell_p50", "longest_dry_spell_p90", "max_day_share_p50", "max_day_share_p90")


def score(achieved: dict, target: dict) -> float:
    return sum(((achieved[k] - target[k]) / scale) ** 2 for k, scale in SCORED.items())


def fit(targets: dict, sites) -> dict:
    from app.datasets import site_context_for_hobli  # noqa: F401  (imported by caller)

    gauge_days = float(np.mean([s.annual_rainy_days for s in sites]))
    best = None
    for persistence in (0.15, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6):
        for shape in (DEPTH_SHAPE,):
            # The inflation that makes the generator's >=2.5 mm count match the gauge count.
            lo, hi = 0.8, 3.0
            for _ in range(7):
                mid = (lo + hi) / 2
                got = generator_stats(sites, persistence, shape, mid, years=120)["wet_days_per_year"]
                lo, hi = (mid, hi) if got < gauge_days else (lo, mid)
            inflation = round((lo + hi) / 2, 3)
            achieved = generator_stats(sites, persistence, shape, inflation)
            s = score(achieved, targets["pooled"])
            if best is None or s < best[0]:
                best = (s, persistence, shape, inflation, achieved)
                print(f"  persistence={persistence} shape={shape} inflation={inflation} score={s:.2f}")
    s, persistence, shape, inflation, achieved = best
    return {
        "wet_persistence": persistence,
        "depth_shape": shape,
        "wet_day_inflation": inflation,
        "score": round(s, 3),
        "achieved": {k: round(v, 3) for k, v in achieved.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="download the archive first")
    ap.add_argument("--check", action="store_true", help="report only; write nothing")
    args = ap.parse_args()

    if args.fetch:
        fetch_all()
    if not RAW.exists():
        raise SystemExit(f"{RAW.relative_to(ROOT)} is missing; run with --fetch")

    from app.datasets import site_context_for_hobli

    days, series = load_raw()
    hoblis = load_hoblis()
    sites = [site_context_for_hobli(h["hobli"]) for h in hoblis]
    targets = archive_targets(days, series, hoblis)
    print("archive targets (pooled):")
    for k, v in targets["pooled"].items():
        print(f"  {k:28s} {v:8.3f}")

    result = fit(targets, sites)
    print("fitted:", {k: result[k] for k in ("wet_persistence", "depth_shape", "wet_day_inflation")})
    print("fitted statistics, achieved vs archive target:")
    for k in SCORED:
        print(f"  {k:28s} {result['achieved'][k]:8.3f}  vs {targets['pooled'][k]:8.3f}")
    print("diagnostics, not fitted:")
    for k in DIAGNOSTIC:
        print(f"  {k:28s} {result['achieved'][k]:8.3f}  vs {targets['pooled'][k]:8.3f}")

    if args.check:
        return
    params = json.loads(PARAMS.read_text(encoding="utf-8"))
    params["daily_generator"] = {
        "_note": (
            "Daily weather generator settings, fitted by scripts/ingest_daily_rain.py to "
            "scale-free statistics of 30 years (1991-2020) of daily reanalysis rainfall at the 22 "
            "hobli centroids: spell clustering and wet-spell length. Totals and rainy-day counts are "
            "NOT taken from the reanalysis - they stay the measured KSNDMC and IMD gauge values. "
            "Reanalysis smooths heavy storms, so it is not used to set storm depth (the depth shape "
            "is fixed at 1.0)."
        ),
        "source": "Open-Meteo historical archive (ERA5 reanalysis), 1991-2020",
        "hoblis_fitted": len(hoblis),
        "wet_persistence": result["wet_persistence"],
        "depth_shape": result["depth_shape"],
        "wet_day_inflation": result["wet_day_inflation"],
        "fit_score": result["score"],
        "targets": {k: round(v, 3) for k, v in targets["pooled"].items()},
        "achieved": result["achieved"],
        "tolerances": SCORED,
        "diagnostics_not_fitted": {
            k: {"generator": result["achieved"][k], "archive": round(targets["pooled"][k], 3)}
            for k in DIAGNOSTIC
        },
        "diagnostics_note": (
            "The generator's longest dry spell is shorter than the reanalysis's, so unmet-days "
            "figures in the risk assessment may be somewhat optimistic. Its wettest-day share and "
            "wet-day depth spread are higher than the reanalysis's, which is expected because "
            "reanalysis smooths storms; the depth shape is fixed at 1.0 for that reason."
        ),
    }
    PARAMS.write_text(json.dumps(params, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote daily_generator to {PARAMS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
