"""Persistence for registered systems and their tank readings (SQLite, stdlib).

Only what the advisor and calibration need is stored: the physical description of a
system, the household inputs it was designed from, and dated tank levels. The pin is
rounded to three decimals (about 100 m) and no name, address or contact detail is
ever taken.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import date, datetime, timezone
from typing import Any

from app.config import state_dir

SCHEMA = """
CREATE TABLE IF NOT EXISTS systems (
    id TEXT PRIMARY KEY,
    label TEXT,
    created_at TEXT NOT NULL,
    hobli TEXT NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    inputs_json TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    efficiency_scale REAL NOT NULL DEFAULT 1.0,
    calibration_json TEXT
);
CREATE TABLE IF NOT EXISTS readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    system_id TEXT NOT NULL REFERENCES systems(id) ON DELETE CASCADE,
    day TEXT NOT NULL,
    level_litres REAL NOT NULL,
    note TEXT,
    UNIQUE (system_id, day)
);
"""


class NotFound(LookupError):
    """No such system."""


def _connect() -> sqlite3.Connection:
    directory = state_dir()
    directory.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(directory / "rwh.sqlite3")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def _system_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "label": row["label"],
        "created_at": row["created_at"],
        "hobli": row["hobli"],
        "lat": row["lat"],
        "lon": row["lon"],
        "inputs": json.loads(row["inputs_json"]),
        "spec": json.loads(row["spec_json"]),
        "efficiency_scale": row["efficiency_scale"],
        "calibration": json.loads(row["calibration_json"]) if row["calibration_json"] else None,
    }


def create_system(
    label: str | None,
    hobli: str,
    lat: float,
    lon: float,
    inputs: dict[str, Any],
    spec: dict[str, Any],
) -> dict[str, Any]:
    system_id = uuid.uuid4().hex[:12]
    with closing(_connect()) as conn, conn:
        conn.execute(
            "INSERT INTO systems (id, label, created_at, hobli, lat, lon, inputs_json, spec_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                system_id,
                label,
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                hobli,
                round(lat, 3),
                round(lon, 3),
                json.dumps(inputs),
                json.dumps(spec),
            ),
        )
    return get_system(system_id)


def get_system(system_id: str) -> dict[str, Any]:
    with closing(_connect()) as conn:
        row = conn.execute("SELECT * FROM systems WHERE id = ?", (system_id,)).fetchone()
    if row is None:
        raise NotFound(system_id)
    return _system_row(row)


def add_reading(system_id: str, day: date, level_litres: float, note: str | None) -> None:
    get_system(system_id)
    with closing(_connect()) as conn, conn:
        conn.execute(
            "INSERT INTO readings (system_id, day, level_litres, note) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(system_id, day) DO UPDATE SET level_litres = excluded.level_litres, "
            "note = excluded.note",
            (system_id, day.isoformat(), level_litres, note),
        )


def list_readings(system_id: str) -> list[dict[str, Any]]:
    get_system(system_id)
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT day, level_litres, note FROM readings WHERE system_id = ? ORDER BY day",
            (system_id,),
        ).fetchall()
    return [
        {"date": r["day"], "tank_level_litres": r["level_litres"], "note": r["note"]} for r in rows
    ]


def save_calibration(system_id: str, scale: float, calibration: dict[str, Any]) -> None:
    get_system(system_id)
    with closing(_connect()) as conn, conn:
        conn.execute(
            "UPDATE systems SET efficiency_scale = ?, calibration_json = ? WHERE id = ?",
            (scale, json.dumps(calibration), system_id),
        )


def delete_system(system_id: str) -> None:
    get_system(system_id)
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM systems WHERE id = ?", (system_id,))
