"""Rainfall forecast and archive lookups (Open-Meteo, no API key).

The only data that leaves the machine is a latitude and longitude rounded to two
decimals (about a kilometre) and a date range. Nothing identifies the household.

Both functions take an optional ``fetch`` callable so that tests and offline use
never touch the network, and both raise :class:`WeatherUnavailable` rather than
guessing when the service cannot be reached.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
TIMEOUT_SECONDS = 8.0
MAX_FORECAST_DAYS = 16

Fetch = Callable[[str], dict]


class WeatherUnavailable(RuntimeError):
    """The weather service could not be reached or returned something unusable."""


@dataclass(frozen=True)
class DayForecast:
    day: date
    rain_mm: float
    probability_pct: float | None


def _http_get_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "rwh-advisor/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310
            return json.load(response)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        raise WeatherUnavailable(f"weather service unavailable: {exc}") from exc


def _query(base: str, **params: object) -> str:
    return f"{base}?{urllib.parse.urlencode(params)}"


def _coords(lat: float, lon: float) -> dict[str, float]:
    return {"latitude": round(lat, 2), "longitude": round(lon, 2)}


def fetch_forecast(
    lat: float, lon: float, days: int = 7, fetch: Fetch | None = None
) -> list[DayForecast]:
    """Daily rain forecast starting today, local (IST) days."""
    days = max(1, min(int(days), MAX_FORECAST_DAYS))
    url = _query(
        FORECAST_URL,
        **_coords(lat, lon),
        daily="precipitation_sum,precipitation_probability_max",
        forecast_days=days,
        timezone="Asia/Kolkata",
    )
    payload = (fetch or _http_get_json)(url)
    try:
        daily = payload["daily"]
        out = []
        for i, d in enumerate(daily["time"]):
            rain = daily["precipitation_sum"][i]
            prob = (daily.get("precipitation_probability_max") or [None] * len(daily["time"]))[i]
            out.append(
                DayForecast(
                    day=date.fromisoformat(d),
                    rain_mm=float(rain) if rain is not None else 0.0,
                    probability_pct=float(prob) if prob is not None else None,
                )
            )
        return out
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise WeatherUnavailable(f"unexpected forecast response: {exc}") from exc


def fetch_archive_rain(
    lat: float, lon: float, start: date, end: date, fetch: Fetch | None = None
) -> dict[date, float]:
    """Observed (reanalysis) daily rain for ``start``..``end`` inclusive.

    This is a gridded product, not a rain gauge at the roof. It is good for the
    pattern of wet and dry days and rough totals, and biased for individual
    storms - the calibration module accounts for that by fitting a scale rather
    than trusting single events.
    """
    if end < start:
        raise ValueError("end date is before start date")
    end = min(end, date.today() - timedelta(days=1))
    if end < start:
        return {}
    url = _query(
        ARCHIVE_URL,
        **_coords(lat, lon),
        start_date=start.isoformat(),
        end_date=end.isoformat(),
        daily="precipitation_sum",
        timezone="Asia/Kolkata",
    )
    payload = (fetch or _http_get_json)(url)
    try:
        times = payload["daily"]["time"]
        rain = payload["daily"]["precipitation_sum"]
        return {
            date.fromisoformat(t): (float(r) if r is not None else 0.0)
            for t, r in zip(times, rain)
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise WeatherUnavailable(f"unexpected archive response: {exc}") from exc
