"""Learning a household's own system from its tank readings.

The design model assumes a roof delivers ``runoff x efficiency`` of the rain that
falls on it. Real roofs differ: a leaking gutter, a clogged filter, a shaded or
sagging catchment. The README admits that no surveyed installations were available
to check the model against. This module closes that loop one household at a time.

The household records the tank level now and then. Between each pair of readings
we replay the actual rain (from a gridded archive) through the same daily tank used
everywhere else and ask which single scale ``k`` on the roof inflow reproduces what
was observed. ``k = 1`` means the design assumption was right, ``k = 0.7`` means
the roof delivers 70% of it.

It is a Bayesian grid fit with one parameter, deliberately:

* **Prior.** ``k ~ Normal(1, 0.25)``. With no usable readings the answer stays at
  the design value instead of lurching on one noisy number.
* **Likelihood.** Level errors are Normal with a standard deviation of
  ``SIGMA_OBS`` of tank capacity - reading a tank gauge by eye is not precise.
* **Censoring.** A tank that read full cannot say how much *more* water arrived,
  nor can one that read empty say how much was missing. Those intervals only
  count against ``k`` when the model predicts the wrong side.

The result carries a 90% credible interval and a plain confidence label, so a
household with two readings is told it is guessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from app.core.lifecycle import SystemSpec, step_day

K_MIN, K_MAX, K_STEP = 0.3, 1.6, 0.005
PRIOR_MEAN, PRIOR_SD = 1.0, 0.25
#: Standard deviation of a tank-level reading, as a fraction of capacity.
SIGMA_OBS = 0.05
#: An interval is informative only if k moves its predicted end level by this much.
MIN_INFORMATION = 0.01
#: Archive rain may be missing for a few days; beyond this the interval is skipped.
MAX_MISSING_FRACTION = 0.3
FULL, EMPTY = 0.98, 0.02


@dataclass(frozen=True)
class Reading:
    day: date
    level_litres: float


@dataclass(frozen=True)
class CalibrationResult:
    status: str
    scale: float
    credible_low: float
    credible_high: float
    confidence: str
    intervals_used: int
    intervals_skipped: int
    rmse_litres_design: float | None
    rmse_litres_fitted: float | None
    interpretation: str

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "roof_efficiency_scale": round(self.scale, 3),
            "credible_interval_90": [round(self.credible_low, 3), round(self.credible_high, 3)],
            "confidence": self.confidence,
            "intervals_used": self.intervals_used,
            "intervals_skipped": self.intervals_skipped,
            "rmse_litres_with_design_assumption": (
                None if self.rmse_litres_design is None else round(self.rmse_litres_design)
            ),
            "rmse_litres_after_fit": (
                None if self.rmse_litres_fitted is None else round(self.rmse_litres_fitted)
            ),
            "interpretation": self.interpretation,
        }


def _predict(
    spec: SystemSpec, start_level: float, days: list[date], rain: dict[date, float], k: float
) -> float:
    level = start_level
    for d in days:
        level = step_day(spec, level, rain.get(d, 0.0), d.month, k).level_litres
    return level


def _residual(pred: float, obs: float, cap: float) -> float:
    """Normalised level error, zero where a full or empty reading is censored."""
    if obs >= FULL * cap and pred >= obs:
        return 0.0
    if obs <= EMPTY * cap and pred <= obs:
        return 0.0
    return (pred - obs) / cap


def fit_efficiency(
    spec: SystemSpec,
    readings: list[Reading],
    rain_by_day: dict[date, float],
) -> CalibrationResult:
    """Fit the roof-delivery scale from consecutive tank readings."""
    cap = spec.tank_capacity_litres
    if cap <= 0:
        return _prior_only("This design has no storage tank, so there is nothing to calibrate.", 0, 0)

    ordered = sorted({r.day: r for r in readings}.values(), key=lambda r: r.day)
    grid = np.arange(K_MIN, K_MAX + K_STEP / 2, K_STEP)

    intervals: list[tuple[Reading, Reading, list[date]]] = []
    skipped = 0
    for a, b in zip(ordered, ordered[1:]):
        days = [a.day + timedelta(days=i) for i in range(1, (b.day - a.day).days + 1)]
        missing = sum(1 for d in days if d not in rain_by_day)
        if not days or missing / len(days) > MAX_MISSING_FRACTION:
            skipped += 1
            continue
        lo = _predict(spec, a.level_litres, days, rain_by_day, K_MIN)
        hi = _predict(spec, a.level_litres, days, rain_by_day, K_MAX)
        if abs(hi - lo) / cap < MIN_INFORMATION:
            skipped += 1
            continue
        intervals.append((a, b, days))

    if not intervals:
        return _prior_only(
            "Not enough informative readings yet - the design value is kept. Readings are "
            "informative when rain fell between them and the tank was neither full nor "
            "empty throughout.",
            0,
            skipped,
        )

    sse = np.zeros_like(grid)
    for a, b, days in intervals:
        for i, k in enumerate(grid):
            pred = _predict(spec, a.level_litres, days, rain_by_day, float(k))
            sse[i] += _residual(pred, b.level_litres, cap) ** 2

    neg_log = sse / (2 * SIGMA_OBS**2) + (grid - PRIOR_MEAN) ** 2 / (2 * PRIOR_SD**2)
    post = np.exp(-(neg_log - neg_log.min()))
    post /= post.sum()
    cdf = np.cumsum(post)
    k_map = float(grid[int(np.argmin(neg_log))])
    low = float(grid[int(np.searchsorted(cdf, 0.05))])
    high = float(grid[min(int(np.searchsorted(cdf, 0.95)), len(grid) - 1)])

    def rmse(k: float) -> float:
        errs = []
        for a, b, days in intervals:
            pred = _predict(spec, a.level_litres, days, rain_by_day, k)
            errs.append(_residual(pred, b.level_litres, cap) * cap)
        return float(np.sqrt(np.mean(np.square(errs))))

    width = high - low
    n = len(intervals)
    confidence = "high" if n >= 8 and width <= 0.25 else "medium" if n >= 4 and width <= 0.5 else "low"
    return CalibrationResult(
        status="fitted",
        scale=k_map,
        credible_low=low,
        credible_high=high,
        confidence=confidence,
        intervals_used=n,
        intervals_skipped=skipped,
        rmse_litres_design=rmse(1.0),
        rmse_litres_fitted=rmse(k_map),
        interpretation=_interpret(k_map, low, high, confidence),
    )


def _interpret(k: float, low: float, high: float, confidence: str) -> str:
    pct = abs(k - 1.0) * 100
    if low <= 1.0 <= high:
        verdict = (
            "Your readings are consistent with the design assumption - the roof delivers about "
            "what the model expects."
        )
    elif k < 1.0:
        verdict = (
            f"Your roof delivers roughly {pct:.0f}% less than the design assumed. Check gutters "
            "for leaks and overflow, the first-flush chamber and the inlet filter."
        )
    else:
        verdict = (
            f"Your roof delivers roughly {pct:.0f}% more than the design assumed, so the design "
            "was cautious. Gridded rain data can also under-read local storms."
        )
    return f"{verdict} Confidence {confidence}."


def _prior_only(message: str, used: int, skipped: int) -> CalibrationResult:
    return CalibrationResult(
        status="insufficient_data",
        scale=1.0,
        credible_low=PRIOR_MEAN - 1.645 * PRIOR_SD,
        credible_high=PRIOR_MEAN + 1.645 * PRIOR_SD,
        confidence="none",
        intervals_used=used,
        intervals_skipped=skipped,
        rmse_litres_design=None,
        rmse_litres_fitted=None,
        interpretation=message,
    )
