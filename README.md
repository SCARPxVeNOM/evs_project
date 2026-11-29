# Rainwater Harvesting Advisor — Bengaluru

A decision-support system for household rainwater harvesting. Given a map pin and a
few household details, it recommends a structure (storage tank, recharge pit,
borewell recharge, or a combination), sizes and costs it, and states in plain terms
how reliably it will perform. Once built, the system continues to work with the
household: it issues week-ahead advice from the live rain forecast and learns how
the household's own roof performs from tank readings.

Environmental Science project (BAIP508), Department of AI & ML, BMS Institute of
Technology & Management. The original brief is `READMEgovind.pdf`.

> **Planning estimates, not an engineering design.** Every figure is intended to
> support a decision about whether, and roughly what, to build. A site visit, a
> soil percolation test and a licensed plumber's drawing remain necessary.

---

## At a glance: what makes it different

| | A typical calculator or installer quote | This system |
|---|---|---|
| Answer | One annual figure, `rain × area × runoff` | A distribution: *"in 9 years out of 10, at least 39% of demand"* |
| When it is used | Once, before building | Before **and after**: weekly advice and ongoing checks |
| Validation | None | Learns from the household's own tank readings and restates its promise |
| Weather | Annual average, or a flat percentage for a dry year | 124 real analog years, spells fitted to 30 years of daily data, cloudburst exposure |
| Uncertainty | Hidden | Reported, with confidence labels and the model's known gaps disclosed |
| Reading it | Tables and jargon | A plain-language summary first; every table one tab away |
| Data | Opaque | Provenance graded per number; raw sources vendored; tests pinned to IS 15797, CGWB and the Karnataka byelaw |
| Privacy | Often an account and a quote request | No account; a pin rounded to about 100 m; nothing saved unless you choose to track |

These are differences from the typical single-figure calculator, not a claim that no
other system does any one of them. The combination is what is distinctive, and the
sections below say what each part does and does not establish.

---

## Contents

1. [Capabilities](#capabilities)
2. [What distinguishes this system](#what-distinguishes-this-system) (the novelty in detail)
3. [Quick start](#quick-start)
4. [Methodology](#methodology)
5. [Data](#data)
6. [API reference](#api-reference)
7. [Project layout](#project-layout)
8. [Testing](#testing)
9. [Limitations](#limitations)
10. [Sustainability goals and related work](#sustainability-goals-and-related-work)

---

## Capabilities

| Capability | Description |
|---|---|
| Harvest estimate | Hobli-level KSNDMC rainfall, roof area and runoff coefficient, net of first-flush and filter losses (IS 15797). |
| Structure recommendation | Rule engine with a calibrated ML classifier alongside; disagreements are reported, not hidden. |
| Sizing and costing | Tank volume, recharge-pit geometry and borewell recharge from the design storm and dry spell; itemised cost, saving and payback. |
| Byelaw check | Whether harvesting is mandatory for the plot size and whether the design complies with the Karnataka byelaw. |
| Dry-year outlook | The same build under the real monthly pattern of the eight driest years on record. |
| **Risk assessment** | Daily stochastic simulation across 2,000 synthetic years: a reliability *distribution* and a 90%-confidence planning figure. |
| **Forecast advisor** | Week-ahead actions from the live rain forecast and the current tank level. |
| **Self-calibration** | Fits the delivery of a household's own roof from tank readings, then restates the guarantee. |
| Interface | Three tabs: a **Summary** in plain words (what to build, what it costs, how dependable), **Full details** with every table and chart, and **Keep it working** for live tracking. Areas in sq ft or m², a short form with optional details, inline validation, and a phone-friendly layout. |

---

## What distinguishes this system

Rainwater calculators and installer quotations generally stop at an annual
estimate, `rainfall × area × runoff coefficient`, produced once, before anything is
built. Seven things here address what that approach leaves out; the first three are
new capabilities, the rest are how the system earns trust.

### 1. A risk-based performance guarantee

An average hides the years in which a household is actually short of water. The
risk assessment simulates the tank day by day over thousands of years and reports
the figure a household can plan around:

> *In 9 years out of 10 this design supplies at least 39% of your non-potable
> demand from rainwater; the average year supplies 50%.*

The figures above are a worked result of the model for a 111 m² RCC roof with a
7,500 L tank in south Bengaluru, not a measurement. The same system is reported at 61% by the monthly
balance; the daily simulation attributes about 11 percentage points of that to the
monthly time step, which lets a small tank use rain that a daily step shows
overflowing. That bias was a documented limitation of the original model and is now
quantified in every report.

The assessment also reports the chance of covering at least 50%, 70% and 90% of
demand, days per year without tank water, the longest unsupplied spell in a bad
year, overflow frequency, and cloudburst exposure including the share of water a
recharge pit would be unable to absorb.

### 2. A forecast-aware advisor

For a registered system the advisor combines the current tank level with the
Open-Meteo forecast and returns prioritised actions, each citing the forecast
figure that triggered it:

- heavy rain ahead: clear gutters, first-flush chamber and pit inlet;
- tank forecast to fill: expected overflow volume, where it will go, and a prompt
  to use stored water first;
- tank low with no useful rain forecast: days of supply remaining, and when to
  arrange a backup;
- rain approaching: empty the first-flush chamber and check the filter.

Advice is rule-based and explicit about its basis. Forecasts can be wrong, and the
response says so.

### 3. Self-calibration from the household's own readings

The README of the original project noted that no surveyed installations were
available to validate the model. This closes that gap one household at a time. A
household logs the tank level occasionally; the system replays the actual rain
between readings through the same daily tank model and infers the single factor by
which the roof's real delivery differs from the design assumption. A leaking gutter
or clogged filter appears as a factor below 1, and the guarantee is restated
(illustrative output):

```
roof delivers 62% of the design assumption (90% range 51-74%)
planning figure: 39% -> 27%
```

The fit is Bayesian and deliberately small: one parameter, a prior centred on the
design value, a stated reading error, and censoring for tanks that read full or
empty. With few readings the answer stays near the design value and the confidence
is reported as low.

### 4. A weather model grounded in evidence, with its gaps disclosed

The tank is simulated on synthetic years built from real ones: 124 years of the IMD
Bengaluru record are resampled so that the shape of a bad year (a collapsed
September, a wet December) survives. Within each month, wet and dry days follow a
Markov chain whose persistence is **fitted to 30 years of daily rainfall at all 22
hobli centroids**, while rain totals and rainy-day counts stay the measured gauge
values. The fit reproduces the archive's wet-day clustering (lag-1 autocorrelation
0.408 against 0.400) and is recomputed from scratch in the test suite.

What makes this unusual is that the gaps are published rather than buried: the
generator's dry spells are about 20 days shorter than the reanalysis's, so unmet-days
figures may be optimistic, and the risk report says so. See
[How the generator is fitted](#how-the-generator-is-fitted).

### 5. Honest about what it does not know

Uncertainty is part of the output, not a footnote:

- every location and recommendation response grades its data separately
  (`rainfall_data_grade`, `data_grade`), because rainfall is measured while soil and
  groundwater are estimates, and the interface prints both;
- SoilGrids is used as a **cross-check** that flags six hoblis where shrink-swell
  clay may defeat a recharge pit, rather than as an input that would make the
  model look more precise than it is;
- the classifier's 96% accuracy is stated alongside the fact that its labels come
  from the rule engine, so it is largely an imitator;
- the monthly model's optimism is measured (about 11 percentage points for the
  worked example) and shown, not hidden;
- calibration reports a 90% credible interval and a confidence label, and stays near
  the design value when it has too little data.

### 6. Built to be read by someone who is not an expert

The results open on a **Summary** with no tables: the answer in three plain
sentences, four numbers, what to build, and a short "good to know" list. Areas are
entered in square feet by default, the form asks for four things before offering
optional details, mistakes are explained next to the field, and an example house
fills the form in one click. Every table, chart and cross-check is one tab away in
**Full details**, and the technical decision breakdown is folded by default. The
layout works on a phone.

### 7. Reproducible and auditable

All raw sources (KSNDMC, IMD, ISRIC, and the daily reanalysis) are vendored in
`data/raw/`, so every shipped number can be traced to a file and every fit re-run
offline; re-running the daily-rain fit reproduces the committed parameters exactly.
No design constant is hard-coded: each lives in `data/parameters.json`. Simulation
results are deterministic for a seed. 310 tests include numbers pinned to IS 15797, a
CGWB design manual and the Karnataka byelaw, plus property tests (water is conserved,
a bigger tank never supplies less, calibration recovers a known roof factor).

### 8. Privacy by design

No account, no name, no address. The forecast and archive lookups send only a pin
rounded to about 1 km. A tracked system stores the pin rounded to about 100 m, the
design and tank readings in a local file that is git-ignored, and can be deleted
from the interface at any time.

---

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
python -m ml.train --regenerate  # builds the training set and the classifier
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000/> for the map interface or
<http://127.0.0.1:8000/docs> for the generated API reference. The application runs
without a trained model, falling back to the rule engine and reporting this in
`/api/health`. Tested on Python 3.12.

Registered systems and tank readings are stored in a local SQLite file under
`state/` (override with `RWH_STATE_DIR`). The forecast and the calibration archive
are fetched from Open-Meteo; see [Privacy](#privacy).

---

## Methodology

```
inputs -> harvest potential -> structure decision -> sizing -> cost
                                      |                          |
                                      +--> monthly balance ------+--> saving, payback
                                      |
                                      +--> daily stochastic simulation --> risk assessment
                                                     |
                      registered system <-- readings --> calibration --> restated guarantee
                                |
                                +-- live forecast --> advisor
```

`app/core/engine.py:recommend()` is the single entry point and is a pure function of
a `SiteContext` and `HouseholdInputs`: no HTTP and no file I/O.

### Structure decision

A deterministic rule engine (`recommender.py`) scores storage against recharge from
roof area, infiltration rate, groundwater depth and category, demand coverage and
existing borewell. A scikit-learn classifier learns the same decision from 16
features. The `engine` parameter selects how they interact:

| Mode | Behaviour |
|---|---|
| `auto` (default) | Rules decide; the classifier runs alongside and any disagreement is reported in the `ml` block. |
| `rules` | Classifier not consulted. |
| `ml` | Classifier's label is used only if the site can physically take the implied structures; otherwise the rules stand. |

Sizing, costing and the water balance are always deterministic. The model selects
the structure *type* only, never a dimension or a price.

### Risk simulation (`app/core/stochastic.py`)

Each simulated year is built in three steps:

1. **Analog year.** One of the 124 years of the IMD Bengaluru record is drawn. Its
   month-by-month rainfall, relative to the record mean for that month, scales the
   hobli's own KSNDMC normals. Resampling real years preserves the real shape of a
   bad year and the real year-to-year spread, and keeps the site climate unchanged
   on average.
2. **Wet and dry days.** Within each month a two-state Markov chain places wet days
   in spells, with the count following the hobli's rainy-day normal. The spell
   persistence is fitted to 30 years of daily rainfall (see below).
3. **Daily depths.** The monthly total is split across the wet days with
   exponentially distributed weights, producing many modest days and a few heavy
   ones.

The tank is then balanced daily (first flush diverted per event, demand drawn daily,
spill only when full) and vectorised across years, so 2,000 years run in roughly
0.15 s. A warm-up year precedes each reported year, and results are reproducible
for a given seed.

#### How the generator is fitted

`scripts/ingest_daily_rain.py` downloads 30 years (1991–2020) of daily rainfall at
each of the 22 hobli centroids from the Open-Meteo historical archive (ERA5
reanalysis; no key required) and vendors it in `data/raw/`, so the fit is
reproducible offline. The generator's settings are then searched so that its output
reproduces the archive's clustering of wet days, and written to
`data/parameters.json` under `daily_generator` with the targets and what was achieved.

| Statistic (pooled over 22 hoblis) | Archive | Generator | Fitted |
|---|---|---|---|
| Lag-1 autocorrelation of wet days | 0.400 | 0.408 | yes |
| Mean wet-spell length (days) | 1.93 | 1.95 | yes |
| Wet days per year | gauge count | gauge count | by construction |
| Longest dry spell, median (days) | 96 | 74 | no |
| Longest dry spell, 90th percentile (days) | 122 | 110 | no |
| Wettest day as share of annual total, 90th pct | 0.077 | 0.145 | no |

Two points matter for reading these honestly:

- **The archive is not a gauge record.** At a south Bengaluru point it reads about
  913 mm a year with 94 days of 2.5 mm or more, against roughly 820 mm and 48 days
  from the KSNDMC and IMD data. It drizzles too often and is loose on totals, so
  totals and rainy-day counts are never taken from it. Its wet-day threshold is
  matched to the gauge count before any statistic is measured, and only scale-free
  properties are fitted.
- **Three statistics are reported but deliberately not fitted.** Reanalysis smooths
  heavy storms, so its wettest-day share and depth spread are floors; the generator
  is heavier-tailed, which is the safer direction for cloudburst risk. The depth
  shape is therefore fixed at 1.0 rather than fitted. In the other direction, the
  generator's dry spells are about 20 days shorter than the archive's at the median,
  so **unmet-days figures may be somewhat optimistic**. The risk report says so.

### Calibration (`app/core/calibration.py`)

A grid posterior over a single roof-delivery factor `k`:

- prior `k ~ Normal(1, 0.25)`;
- level errors `Normal(0, 0.05 × tank capacity)`;
- a tank that read full cannot say how much more water arrived, and one that read
  empty cannot say how much was missing, so such intervals count only when the
  model predicts the wrong side;
- intervals with no informative rain, or with more than 30% missing weather, are
  skipped, not guessed.

The result is the most probable `k`, a 90% credible interval, a confidence label,
and the error before and after the fit. Rain between readings comes from the
Open-Meteo reanalysis archive, a gridded product that is good for the pattern of
wet and dry days and biased for individual storms; fitting a scale across many
intervals mitigates, but does not remove, that bias.

### Classifier tuning

`ml/train.py` searches four model families by randomised cross-validation and
calibrates the winner. Selection is on macro F1, because the labels are strongly
imbalanced (`storage_tank_and_recharge_pit` is over half the samples,
`borewell_recharge` about 2.5%). Probabilities are isotonic-calibrated so that the
reported confidence is meaningful, and the test split is scored once.

| Family | CV macro F1 | Holdout accuracy |
|---|---|---|
| **RandomForestClassifier** | **0.9514** | **0.9608** |
| HistGradientBoostingClassifier | 0.9501 | 0.9592 |
| DecisionTreeClassifier | 0.9440 | 0.9558 |
| ExtraTreesClassifier | 0.9023 | 0.9217 |

The shipped model scores 0.9596 accuracy and 0.9489 macro F1 on the untouched test
split. Calibration reduced expected calibration error from 0.0235 to 0.0028.
`ml/artifacts/metrics.json` records every family's scores, the confusion matrix and
a learning curve. A full search takes about 15 minutes; `--fast` uses fixed
hyperparameters and `--n-iter` controls the search width.

**These accuracy figures should be read with care.** The training labels are
produced by the rule engine itself, with 3% label noise injected, so the classifier
is largely learning to imitate the rules. Tuning makes it a better imitator; it does
not make the advice more correct. Validation against real installations is the
missing piece, which is the motivation for the self-calibration capability above.

---

## Data

| Item | Source | Grade |
|---|---|---|
| Hobli rainfall normals and seasonal split | KSNDMC telemetric gauges via [OpenCity](https://data.opencity.in/dataset/karnataka-annual-rainfall-districts-taluks-and-hoblis) | measured |
| Month-by-month shape within each season | IMD 1991–2020 Bengaluru normals via [OpenCity](https://data.opencity.in/dataset/bengaluru-rainfall) | measured (city-wide) |
| Dry-year pattern and analog years | IMD Bengaluru monthly records, 1901–2025 | measured |
| Spell structure of daily rain | Open-Meteo archive (ERA5 reanalysis), 1991–2020, 22 hobli centroids | reanalysis; scale-free statistics only |
| Soil classification | ISRIC SoilGrids 2.0 WRB class at each hobli centroid | measured, low confidence |
| Infiltration rate | Texture-based typical rates, cross-checked against SoilGrids | reference estimate |
| Groundwater depth and category | CGWB / India-WRIS 2022 | reference estimate |
| Rainy-day counts | Scaled from the IMD City ratio | derived |
| Zones and population density | OpenCity ward data, Census 2011 | reference estimate |
| Unit costs | Bengaluru market rates, 2025 base year | indicative |
| Forecast and recent rain | [Open-Meteo](https://open-meteo.com/) | model / reanalysis |
| Basemap | OpenStreetMap | n/a |

Provenance travels with the data. Every location and recommendation response
carries `rainfall_data_grade` and `data_grade` separately, because rainfall is
measured while soil and groundwater are not, and the interface prints both on the
assessment sheet. All raw sources are vendored in `data/raw/`, so ingestion is
reproducible offline.

### Refreshing the data

Run in order; each script accepts `--check` to validate without writing.

```bash
python scripts/ingest_city_monthly.py   # IMD monthly normals and dry-year pattern
python scripts/ingest_ksndmc.py         # KSNDMC hobli normals
python scripts/ingest_soilgrids.py      # ISRIC soil classification
python scripts/ingest_daily_rain.py     # refit the daily generator (add --fetch to re-download)
python -m ml.train --regenerate         # retrain; features have moved
```

`--regenerate` matters: `ml.train` otherwise reuses a cached training set and the
model would be fitted to the old site data.

### Soil classification as a cross-check, not an input

SoilGrids classes are reported alongside the assumed infiltration rate but do not
set it. Across all 22 hoblis SoilGrids returns only two modal classes (Luvisols and
Lixisols) at 32–55% confidence; driving the rate from them collapses the spread to
12.3–18.6 mm/h, so every hobli would clear the 5 mm/h recharge-pit screen and
infiltration would stop discriminating. Instead, where SoilGrids places meaningful
probability on Vertisols (shrink-swell clay, which defeats a percolation pit) but
the assumed rate says the ground drains freely, the hobli is flagged and the report
carries a caveat. Six hoblis currently trip it.

---

## API reference

### Design

| Route | Purpose |
|---|---|
| `GET /api/health` | Liveness, loaded data, model status |
| `GET /api/parameters` | Form defaults, allowed values and key constants |
| `GET /api/hoblis`, `GET /api/zones` | Coverage for the map |
| `GET /api/location` | Site lookup for a pin: hobli, soil, groundwater, zone |
| `GET /api/rainfall` | Monthly rainfall for a pin or hobli |
| `GET /api/model` | Classifier metrics, hyperparameters and importances |
| `POST /api/recommend` | Full report, including `dry_year_outlook` and `risk_assessment` |

### Registered systems

| Route | Purpose |
|---|---|
| `POST /api/systems` | Register a design (same body as `/api/recommend`, plus optional `label`) |
| `GET /api/systems/{id}` | Stored system and latest calibration |
| `DELETE /api/systems/{id}` | Remove a system and its readings |
| `POST /api/systems/{id}/readings` | Record a tank level (`tank_level_litres` or `tank_level_pct`) |
| `GET /api/systems/{id}/readings` | List readings |
| `POST /api/systems/{id}/calibrate` | Fit the roof factor from readings; restate the guarantee |
| `GET /api/systems/{id}/advisory` | Week-ahead actions; `days` (1–16) and optional `tank_level_litres` |

```bash
curl -X POST http://127.0.0.1:8000/api/recommend \
  -H 'content-type: application/json' \
  -d '{"lat":12.9352,"lon":77.6245,"roof_area_m2":120,"roof_type":"rcc_flat",
       "open_area_m2":40,"household_size":4,"water_source":"cauvery_and_borewell",
       "has_borewell":true,"plot_area_m2":223}'
```

Either `lat`/`lon` or a `hobli` name is accepted. A weather-service outage returns
`503` with a clear message rather than a guess.

### Privacy

- Only a latitude and longitude rounded to two decimals (about 1 km) and a date
  range are sent to Open-Meteo. No household detail leaves the machine.
- Registered systems store the pin rounded to three decimals (about 100 m), the
  design, and tank readings. No name, address or contact detail is collected.
- `state/` is git-ignored.

---

## Project layout

```
app/
  main.py            FastAPI app, static hosting, error handlers
  api.py             routes
  schemas.py         request validation
  config.py          paths; every constant comes from data/parameters.json
  datasets.py        data loading, nearest-centroid lookup, provenance
  store.py           SQLite persistence for systems and readings
  core/
    calculator.py    harvest potential, effective rainfall, monthly series
    demand.py        household demand, potable vs non-potable split
    recommender.py   rule engine: which structure, and why
    sizing.py        tank, pit and borewell sizing
    balance.py       monthly supply-demand simulation
    stochastic.py    daily weather generator and risk simulation
    lifecycle.py     SystemSpec and the single-day tank step
    calibration.py   Bayesian fit of roof delivery from readings
    advisor.py       forecast-driven actions
    forecast.py      Open-Meteo forecast and archive client
    costing.py       itemised cost, savings and payback
    ml.py            classifier loading and prediction
    engine.py        orchestrates all of the above into one report
ml/                  dataset generation, training, artifacts
data/                hobli, zone, cost and parameter tables; raw sources in data/raw/
scripts/             ingestion scripts
web/                 Leaflet map interface and printable assessment sheet
tests/               pytest suite
```

No constant is hard-coded in `app/core`: runoff coefficients, tariffs, byelaw
thresholds, design storm and storage design days live in `data/parameters.json` and
can be reviewed without touching code. `RWH_DATA_DIR` overrides the data directory.

---

## Testing

```bash
python -m pytest -q      # 310 tests
```

`tests/test_guidelines.py` pins numbers to outside authorities (IS 15797, a CGWB
design manual, the Karnataka byelaw, KSNDMC's published district normal) so that
drift from accepted practice fails a test. The newer suites check properties rather
than snapshots:

- `test_stochastic.py`: generated rain preserves the site climate; water is
  conserved; a larger tank never supplies less; results are deterministic for a
  seed; the daily model is less flattering than the monthly one.
- `test_daily_fit.py`: the vendored archive is 30 years for all 22 hoblis; the fitted
  generator reproduces the archive's spell statistics when recomputed from scratch; the
  gauge rainy-day count is preserved; and the gaps the fit does not close stay disclosed.
- `test_lifecycle.py`: the scalar single-day step matches the vectorised simulator
  exactly; calibration recovers a known roof factor (0.6, 1.0 and 1.25) from
  synthetic readings; dry intervals and full tanks carry no information; the
  advisor's actions follow the forecast; the API is exercised end to end with the
  weather injected, so no test touches the network.

---

## Limitations

These are the ones that would change a decision.

- **Bengaluru only**: 22 hoblis across Bengaluru Urban and four adjoining Bengaluru
  Rural taluks.
- **Nearest-centroid location lookup**, not point-in-polygon. A pin near a hobli
  border can match the neighbour. Every response reports the matched hobli and the
  distance, and warns past 6 km.
- **The weather generator is fitted to reanalysis, not a gauge record.** Totals and
  rainy-day counts are the measured gauge values; spell clustering is fitted to 30
  years of daily reanalysis. Its dry spells are shorter than the reanalysis's (unmet-days
  figures may be optimistic) and its storm depths are unverified against gauges, so
  cloudburst figures are indicative.
- **Analog years are city-wide.** The IMD record is for Bengaluru City and is
  applied to every hobli's own normals.
- **Calibration uses gridded rain**, not a gauge at the roof, and assumes the
  design demand. A household whose consumption differs from the model's will see
  that absorbed into the fitted roof factor.
- **Forecast advice is only as good as the forecast.**
- **Soil infiltration and groundwater are hobli-level reference estimates.**
  Infiltration varies enormously within a hobli and decides whether a recharge pit
  is recommended at all; only a percolation test is a measurement.
- **The classifier imitates the rule engine** (see above); its accuracy is not
  evidence that the advice is correct.
- **Costs are indicative** 2025 Bengaluru rates.
- **Taluk labels are the project's own.** KSNDMC now places Yelahanka, Jala and
  Hesaraghatta in a separate Yelahanka taluk; `data/hoblis.csv` still lists them
  under Bengaluru North. Gauge mapping is unaffected.

---

## Sustainability goals and related work

Supports SDG 6 (Clean Water and Sanitation), SDG 11 (Sustainable Cities and
Communities) and SDG 13 (Climate Action). Builds on GIS and multi-criteria (AHP)
studies of rainwater-harvesting site suitability and ML-based recommendation
systems, as cited in the original brief.
