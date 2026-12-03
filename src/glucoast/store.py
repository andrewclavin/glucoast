"""Local SQLite event store.

Model output is append-only: meal_estimates and estimate_items are never
edited. Human fixes go in item_corrections, a separate layer, so scoring can
always measure what each model actually said.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .schema import EstimatorResult, Meal

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS meal_events (
  event_id          TEXT PRIMARY KEY,
  person_id         TEXT NOT NULL,
  time_utc          TEXT NOT NULL,
  capture_source    TEXT NOT NULL,
  image_path        TEXT,          -- local path to the original, never a URL
  image_sha256      TEXT UNIQUE,   -- one meal per chosen frame
  frame_path        TEXT,          -- the cleaned frame that was sent
  photo_count       INTEGER NOT NULL,
  dropped_json      TEXT NOT NULL DEFAULT '[]',
  confirmed_carbs_g REAL,          -- corrected total once a person confirms
  confirmed_how     TEXT,          -- voice | tap | skipped
  readback_backend  TEXT,
  pump_entry_ts_utc TEXT,          -- matching pump carb entry, if found
  pump_carbs_g      REAL,
  pump_match_min    REAL,          -- minutes between photo and pump entry
  created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS meal_estimates (
  estimate_id     TEXT PRIMARY KEY,
  event_id        TEXT NOT NULL REFERENCES meal_events(event_id),
  backend         TEXT NOT NULL,
  model           TEXT NOT NULL,
  prompt_version  TEXT NOT NULL,
  low_g           REAL,
  high_g          REAL,
  point_g         REAL,
  model_total_g   REAL,
  tags_json       TEXT NOT NULL DEFAULT '[]',
  confidence_note TEXT,
  flags_json      TEXT NOT NULL DEFAULT '[]',
  input_tokens    INTEGER,
  output_tokens   INTEGER,
  cost_usd        REAL,
  latency_ms      INTEGER NOT NULL,
  ran_locally     INTEGER NOT NULL,
  error           TEXT,
  raw_text        TEXT,
  created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_estimates_event ON meal_estimates(event_id);

CREATE TABLE IF NOT EXISTS estimate_items (
  item_id        TEXT PRIMARY KEY,
  estimate_id    TEXT NOT NULL REFERENCES meal_estimates(estimate_id),
  position       INTEGER NOT NULL,
  name           TEXT NOT NULL,
  weight_g       REAL NOT NULL,
  carb_pct       REAL NOT NULL,
  carbs_g        REAL NOT NULL,
  density_source TEXT NOT NULL DEFAULT 'model'
);
CREATE INDEX IF NOT EXISTS ix_items_estimate ON estimate_items(estimate_id);

CREATE TABLE IF NOT EXISTS item_corrections (
  correction_id TEXT PRIMARY KEY,
  estimate_id   TEXT NOT NULL REFERENCES meal_estimates(estimate_id),
  item_id       TEXT REFERENCES estimate_items(item_id),  -- NULL for a food the model missed
  who           TEXT,
  at_utc        TEXT NOT NULL,
  field         TEXT NOT NULL,   -- name | weight_g | carb_pct | carbs_g | invented | missing
  old_value     TEXT,
  new_value     TEXT,
  via           TEXT             -- voice | tap | cli
);
CREATE INDEX IF NOT EXISTS ix_corrections_item ON item_corrections(item_id);
CREATE INDEX IF NOT EXISTS ix_corrections_estimate ON item_corrections(estimate_id);
"""

CORRECTABLE_FIELDS = {"name", "weight_g", "carb_pct", "carbs_g", "missing", "invented"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self.conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # -- meals ---------------------------------------------------------------

    def find_event_by_hash(self, sha256: str) -> str | None:
        row = self.conn.execute(
            "SELECT event_id FROM meal_events WHERE image_sha256 = ?", (sha256,)
        ).fetchone()
        return row["event_id"] if row else None

    def add_meal(self, meal: Meal, person_id: str, frame_path: Path | None) -> str:
        """Insert a meal, or return the existing event for the same chosen frame."""
        if meal.frame is None:
            raise ValueError("meal has no usable frame")
        existing = self.find_event_by_hash(meal.frame.sha256)
        if existing:
            return existing
        event_id = uuid.uuid4().hex
        self.conn.execute(
            """INSERT INTO meal_events(event_id, person_id, time_utc, capture_source, image_path,
               image_sha256, frame_path, photo_count, dropped_json, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                event_id,
                person_id,
                _iso(meal.taken_at_utc),
                meal.source,
                str(meal.frame.original_path),
                meal.frame.sha256,
                str(frame_path) if frame_path else None,
                len(meal.photos),
                json.dumps([[str(p), r] for p, r in meal.dropped]),
                _now(),
            ),
        )
        self.conn.commit()
        return event_id

    def has_estimate(self, event_id: str, backend: str, model: str, prompt_version: str) -> bool:
        """True if a successful estimate already exists (errors are retried)."""
        row = self.conn.execute(
            """SELECT 1 FROM meal_estimates WHERE event_id=? AND backend=? AND model=?
               AND prompt_version=? AND error IS NULL LIMIT 1""",
            (event_id, backend, model, prompt_version),
        ).fetchone()
        return row is not None

    def add_estimate(self, event_id: str, result: EstimatorResult) -> str:
        est = result.estimate
        estimate_id = uuid.uuid4().hex
        self.conn.execute(
            """INSERT INTO meal_estimates(estimate_id, event_id, backend, model, prompt_version,
               low_g, high_g, point_g, model_total_g, tags_json, confidence_note, flags_json,
               input_tokens, output_tokens, cost_usd, latency_ms, ran_locally, error, raw_text,
               created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                estimate_id,
                event_id,
                result.backend,
                result.model,
                result.prompt_version,
                est.low_g if est else None,
                est.high_g if est else None,
                est.point_g if est else None,
                est.model_total_g if est else None,
                json.dumps(est.tags if est else []),
                est.confidence_note if est else None,
                json.dumps(est.arithmetic_flags if est else []),
                result.input_tokens,
                result.output_tokens,
                result.cost_usd,
                result.latency_ms,
                int(result.ran_locally),
                result.error,
                result.raw_text,
                _now(),
            ),
        )
        if est:
            self.conn.executemany(
                """INSERT INTO estimate_items(item_id, estimate_id, position, name, weight_g,
                   carb_pct, carbs_g, density_source) VALUES (?,?,?,?,?,?,?,?)""",
                [
                    (uuid.uuid4().hex, estimate_id, i, it.name, it.weight_g, it.carb_pct,
                     it.carbs_g, it.density_source)
                    for i, it in enumerate(est.items)
                ],
            )
        self.conn.commit()
        return estimate_id

    def set_pump_match(
        self, event_id: str, ts_utc: str | None, carbs_g: float | None, minutes: float | None
    ) -> None:
        self.conn.execute(
            "UPDATE meal_events SET pump_entry_ts_utc=?, pump_carbs_g=?, pump_match_min=? WHERE event_id=?",
            (ts_utc, carbs_g, minutes, event_id),
        )
        self.conn.commit()

    # -- corrections (separate layer) ----------------------------------------

    def add_correction(
        self,
        item_id: str,
        field: str,
        new_value: str | float | None,
        who: str | None = None,
        via: str = "cli",
    ) -> str:
        """Record a fix to one field of one item the model gave.

        field "invented" marks an item that wasn't on the plate (new_value None).
        """
        if field not in CORRECTABLE_FIELDS - {"missing"}:
            raise ValueError(f"field must be one of {sorted(CORRECTABLE_FIELDS - {'missing'})}")
        row = self.conn.execute("SELECT * FROM estimate_items WHERE item_id=?", (item_id,)).fetchone()
        if row is None:
            raise KeyError(f"no item {item_id}")
        old = row[field] if field in row.keys() else None
        return self._insert_correction(row["estimate_id"], item_id, field, old, new_value, who, via)

    def add_missing_item(
        self,
        estimate_id: str,
        name: str,
        weight_g: float,
        carb_pct: float,
        who: str | None = None,
        via: str = "cli",
    ) -> str:
        """Record a food the model missed entirely."""
        if self.conn.execute(
            "SELECT 1 FROM meal_estimates WHERE estimate_id=?", (estimate_id,)
        ).fetchone() is None:
            raise KeyError(f"no estimate {estimate_id}")
        value = json.dumps({"name": name, "weight_g": weight_g, "carb_pct": carb_pct,
                            "carbs_g": round(weight_g * carb_pct / 100, 1)})
        return self._insert_correction(estimate_id, None, "missing", None, value, who, via)

    def _insert_correction(self, estimate_id, item_id, field, old, new_value, who, via) -> str:
        cid = uuid.uuid4().hex
        self.conn.execute(
            """INSERT INTO item_corrections(correction_id, estimate_id, item_id, who, at_utc, field,
               old_value, new_value, via) VALUES (?,?,?,?,?,?,?,?,?)""",
            (cid, estimate_id, item_id, who, _now(), field,
             None if old is None else str(old), None if new_value is None else str(new_value), via),
        )
        self.conn.commit()
        return cid

    def confirm_meal(self, event_id: str, carbs_g: float, how: str, readback_backend: str | None = None) -> None:
        self.conn.execute(
            "UPDATE meal_events SET confirmed_carbs_g=?, confirmed_how=?, readback_backend=? WHERE event_id=?",
            (carbs_g, how, readback_backend, event_id),
        )
        self.conn.commit()

    # -- reads for scoring ---------------------------------------------------

    def events(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM meal_events ORDER BY time_utc").fetchall()

    def query_df(self, sql: str, params: tuple = ()):
        import pandas as pd

        return pd.read_sql_query(sql, self.conn, params=params)
