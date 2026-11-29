"""HTTP routes.

    GET  /api/health       liveness and what data and model are loaded
    GET  /api/parameters   form defaults and allowed values for the UI
    GET  /api/hoblis       covered hoblis with centroids, for the map
    GET  /api/zones        BBMP zones with population density
    GET  /api/rainfall     monthly rainfall for a pin or a hobli
    GET  /api/location     site lookup for a pin: hobli, soil, groundwater, zone
    GET  /api/model        trained classifier: metrics and feature importances
    POST /api/recommend    the full recommendation report

    POST /api/systems                      register a designed system
    GET  /api/systems/{id}                 the stored system and its calibration
    POST /api/systems/{id}/readings        record a tank level
    GET  /api/systems/{id}/readings        list recorded levels
    POST /api/systems/{id}/calibrate       fit this roof's delivery from the readings
    GET  /api/systems/{id}/advisory        week-ahead actions from the live forecast
    DELETE /api/systems/{id}               forget a system and its readings
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Callable

from fastapi import APIRouter, Depends, HTTPException, Query, Response

from app import __version__
from app.config import open_area_types, param, parameters, roof_types
from app.core import ml as ml_layer
from app.core.engine import ENGINE_MODES, recommend
from app.core.recommender import ALL_LABELS, HOUSE_TYPES, LABEL_TITLES, WATER_SOURCES
from app.datasets import (
    LocationOutOfRangeError,
    SiteContext,
    UnknownHobliError,
    list_hoblis,
    list_zones,
    load_hoblis,
    site_context_for_hobli,
    site_context_for_point,
)
from app import store
from app.core import advisor, calibration, forecast as weather
from app.core.lifecycle import SystemSpec
from app.core.stochastic import simulate_risk
from app.schemas import ReadingRequest, RecommendRequest, SystemCreateRequest

router = APIRouter(prefix="/api")


def _resolve_site(lat: float | None, lon: float | None, hobli: str | None) -> SiteContext:
    try:
        if lat is not None and lon is not None:
            return site_context_for_point(lat, lon)
        if hobli:
            return site_context_for_hobli(hobli)
    except (LocationOutOfRangeError, UnknownHobliError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    raise HTTPException(status_code=400, detail="give either lat and lon, or a hobli name")


@router.get("/health", summary="Service and data status")
def health() -> dict[str, Any]:
    model = ml_layer.load_model()
    return {
        "status": "ok",
        "app_version": __version__,
        "hoblis_loaded": int(len(load_hoblis())),
        "zones_loaded": len(list_zones()),
        "model_trained": model is not None,
    }


@router.get("/parameters", summary="Form defaults, allowed values and key constants")
def get_parameters() -> dict[str, Any]:
    params = parameters()
    return {
        "roof_types": roof_types(),
        "open_area_types": open_area_types(),
        "house_types": HOUSE_TYPES,
        "water_sources": WATER_SOURCES,
        "engine_modes": list(ENGINE_MODES),
        "structure_labels": {label: LABEL_TITLES[label] for label in ALL_LABELS},
        "runoff_coefficients": params["runoff_coefficients"],
        "defaults": {
            "roof_type": "rcc_flat",
            "open_area_type": "paved_concrete",
            "household_size": 4,
            "lpcd": param("demand", "default_lpcd"),
            "non_potable_share": param("demand", "non_potable_share"),
            "storage_design_days": param("storage_design", "design_days"),
            "slope_pct": 2.0,
        },
        "bounding_box": params["bounding_box"],
        "byelaw": params["byelaw"],
        "design_storm_mm_per_hr": param("recharge_design", "design_storm_mm_per_hr"),
        "price_base_year": params["price_base_year"],
    }


@router.get("/hoblis", summary="Hoblis covered by the dataset")
def get_hoblis() -> dict[str, Any]:
    hoblis = list_hoblis()
    return {"count": len(hoblis), "hoblis": hoblis}


@router.get("/zones", summary="BBMP administrative zones")
def get_zones() -> dict[str, Any]:
    zones = list_zones()
    return {"count": len(zones), "zones": zones}


@router.get("/location", summary="Site data for a map pin")
def get_location(
    lat: float | None = Query(None, ge=-90, le=90),
    lon: float | None = Query(None, ge=-180, le=180),
    hobli: str | None = Query(None),
) -> dict[str, Any]:
    site = _resolve_site(lat, lon, hobli)
    return site.as_dict()


@router.get("/rainfall", summary="Monthly rainfall for a location")
def get_rainfall(
    lat: float | None = Query(None, ge=-90, le=90),
    lon: float | None = Query(None, ge=-180, le=180),
    hobli: str | None = Query(None),
) -> dict[str, Any]:
    site = _resolve_site(lat, lon, hobli)
    return {
        "hobli": site.hobli,
        "taluk": site.taluk,
        "district": site.district,
        "annual_rainfall_mm": site.annual_rainfall_mm,
        "annual_rainy_days": site.annual_rainy_days,
        "data_grade": site.data_grade,
        "source_ref": site.source_ref,
        "monthly": [
            {
                "month": m.month,
                "month_name": m.month_name,
                "rainfall_mm": m.rainfall_mm,
                "rainy_days": m.rainy_days,
            }
            for m in site.monthly_rainfall
        ],
    }


@router.get("/model", summary="Trained classifier metrics and feature importances")
def get_model() -> dict[str, Any]:
    info = ml_layer.model_info()
    info["training_metrics_file"] = ml_layer.read_metrics()
    return info


@router.post("/recommend", summary="Full rainwater harvesting recommendation")
def post_recommend(request: RecommendRequest) -> dict[str, Any]:
    site = _resolve_site(request.lat, request.lon, request.hobli)
    try:
        return recommend(site, request.to_inputs())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --------------------------------------------------------------- built systems
#
# Weather lookups are injected so that tests and offline deployments can replace
# them; production uses Open-Meteo.


def forecast_provider() -> Callable[..., list[weather.DayForecast]]:
    return weather.fetch_forecast


def archive_provider() -> Callable[..., dict[date, float]]:
    return weather.fetch_archive_rain


def _load_system(system_id: str) -> dict[str, Any]:
    try:
        return store.get_system(system_id)
    except store.NotFound as exc:
        raise HTTPException(status_code=404, detail=f"no system with id {system_id!r}") from exc


@router.post("/systems", summary="Register a designed system", status_code=201)
def post_system(request: SystemCreateRequest) -> dict[str, Any]:
    site = _resolve_site(request.lat, request.lon, request.hobli)
    try:
        report = recommend(site, request.to_inputs())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    spec = report["system_spec"]
    if spec["tank_capacity_litres"] <= 0:
        raise HTTPException(
            status_code=400,
            detail="this design has no storage tank, so there is no tank to advise or calibrate",
        )
    lat = request.lat if request.lat is not None else site.hobli_lat
    lon = request.lon if request.lon is not None else site.hobli_lon
    system = store.create_system(
        request.label, site.hobli, lat, lon, report["inputs"], spec
    )
    return {
        "system": system,
        "guarantee": report["risk_assessment"]["guarantee"],
        "summary": report["summary"],
    }


@router.get("/systems/{system_id}", summary="A registered system")
def get_system(system_id: str) -> dict[str, Any]:
    return _load_system(system_id)


@router.delete(
    "/systems/{system_id}", summary="Forget a system", status_code=204, response_class=Response
)
def delete_system(system_id: str) -> Response:
    _load_system(system_id)
    store.delete_system(system_id)
    return Response(status_code=204)


@router.post("/systems/{system_id}/readings", summary="Record a tank level", status_code=201)
def post_reading(system_id: str, reading: ReadingRequest) -> dict[str, Any]:
    system = _load_system(system_id)
    capacity = system["spec"]["tank_capacity_litres"]
    litres = (
        reading.tank_level_litres
        if reading.tank_level_litres is not None
        else capacity * (reading.tank_level_pct or 0.0) / 100.0
    )
    if litres > capacity * 1.05:
        raise HTTPException(
            status_code=400,
            detail=f"a level of {litres:,.0f} L exceeds the tank capacity of {capacity:,.0f} L",
        )
    store.add_reading(system_id, reading.date, min(litres, capacity), reading.note)
    return {"recorded": {"date": reading.date.isoformat(), "tank_level_litres": round(litres)},
            "readings": len(store.list_readings(system_id))}


@router.get("/systems/{system_id}/readings", summary="Recorded tank levels")
def get_readings(system_id: str) -> dict[str, Any]:
    _load_system(system_id)
    readings = store.list_readings(system_id)
    return {"count": len(readings), "readings": readings}


@router.post("/systems/{system_id}/calibrate", summary="Fit this roof from tank readings")
def post_calibrate(
    system_id: str,
    archive: Callable[..., dict[date, float]] = Depends(archive_provider),
) -> dict[str, Any]:
    system = _load_system(system_id)
    stored = store.list_readings(system_id)
    readings = [
        calibration.Reading(date.fromisoformat(r["date"]), float(r["tank_level_litres"]))
        for r in stored
    ]
    spec = SystemSpec.from_dict(system["spec"])

    rain: dict[date, float] = {}
    if len(readings) >= 2:
        first, last = min(r.day for r in readings), max(r.day for r in readings)
        try:
            rain = archive(system["lat"], system["lon"], first + timedelta(days=1), last)
        except weather.WeatherUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    result = calibration.fit_efficiency(spec, readings, rain)
    report = result.as_dict()
    if result.status == "fitted":
        site = _resolve_site(system["lat"], system["lon"], None)
        before = simulate_risk(site, spec, monthly_reliability=0.0)
        after = simulate_risk(site, spec, monthly_reliability=0.0, efficiency_scale=result.scale)
        report["guarantee_before"] = before["guarantee"]
        report["guarantee_after"] = after["guarantee"]
        store.save_calibration(system_id, result.scale, report)
    return {"readings_used": len(readings), "calibration": report}


@router.get("/systems/{system_id}/advisory", summary="Week-ahead actions from the forecast")
def get_advisory(
    system_id: str,
    days: int = Query(7, ge=1, le=weather.MAX_FORECAST_DAYS),
    tank_level_litres: float | None = Query(None, ge=0, description="Defaults to the latest reading"),
    fetch: Callable[..., list[weather.DayForecast]] = Depends(forecast_provider),
) -> dict[str, Any]:
    system = _load_system(system_id)
    spec = SystemSpec.from_dict(system["spec"])
    level = tank_level_litres
    level_source = "supplied"
    if level is None:
        stored = store.list_readings(system_id)
        if not stored:
            raise HTTPException(
                status_code=400,
                detail="no tank level known: record a reading or pass tank_level_litres",
            )
        level = float(stored[-1]["tank_level_litres"])
        level_source = f"latest reading ({stored[-1]['date']})"
    try:
        days_forecast = fetch(system["lat"], system["lon"], days)
    except weather.WeatherUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    result = advisor.advise(spec, level, days_forecast, system["efficiency_scale"])
    result["tank_level_source"] = level_source
    result["forecast_source"] = "Open-Meteo model forecast"
    return result
