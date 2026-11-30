"""Match meals to pump carb entries from the t1d-jepa 5-minute grid.

The grid is read-only and stays in its own repo; we only read it by path.
Expected columns: ts_utc (bin start, UTC) and carbs_g (carbs entered on the
pump in that bin; 0 or NaN when none).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

DEFAULT_WINDOW_MIN = 30.0


@dataclass
class PumpMatch:
    event_id: str
    pump_ts_utc: str
    pump_carbs_g: float
    minutes: float  # pump entry time minus photo time (negative: pump first)


def load_pump_entries(grid_path: Path, ts_col: str = "ts_utc", carbs_col: str = "carbs_g") -> pd.DataFrame:
    """Rows of the grid where carbs were entered: columns ts_utc (UTC), carbs_g."""
    grid = pd.read_parquet(grid_path, columns=[ts_col, carbs_col])
    return pump_entries_from_grid(grid, ts_col, carbs_col)


def pump_entries_from_grid(grid: pd.DataFrame, ts_col: str = "ts_utc", carbs_col: str = "carbs_g") -> pd.DataFrame:
    missing = {ts_col, carbs_col} - set(grid.columns)
    if missing:
        raise KeyError(f"grid is missing columns: {sorted(missing)}")
    df = grid[[ts_col, carbs_col]].rename(columns={ts_col: "ts_utc", carbs_col: "carbs_g"})
    df = df[pd.to_numeric(df["carbs_g"], errors="coerce").fillna(0) > 0].copy()
    ts = pd.to_datetime(df["ts_utc"], utc=True)
    df["ts_utc"] = ts
    return df.sort_values("ts_utc").reset_index(drop=True)


def match_meals(
    meals: list[tuple[str, datetime]],
    entries: pd.DataFrame,
    window_min: float = DEFAULT_WINDOW_MIN,
) -> list[PumpMatch]:
    """One-to-one matching: closest pairs first, each pump entry used once.

    meals: (event_id, photo time UTC). Pairs further apart than window_min
    minutes are never matched.
    """
    pairs: list[tuple[float, str, int]] = []
    if entries.empty or not meals:
        return []
    times = entries["ts_utc"]
    for event_id, t in meals:
        t = pd.Timestamp(t).tz_convert("UTC") if pd.Timestamp(t).tzinfo else pd.Timestamp(t, tz="UTC")
        delta_min = (times - t).dt.total_seconds() / 60.0
        close = delta_min[delta_min.abs() <= window_min]
        for idx, d in close.items():
            pairs.append((abs(float(d)), event_id, int(idx)))
    pairs.sort()
    used_meals: set[str] = set()
    used_entries: set[int] = set()
    out: list[PumpMatch] = []
    meal_times = dict(meals)
    for _, event_id, idx in pairs:
        if event_id in used_meals or idx in used_entries:
            continue
        used_meals.add(event_id)
        used_entries.add(idx)
        row = entries.loc[idx]
        t = pd.Timestamp(meal_times[event_id])
        t = t.tz_convert("UTC") if t.tzinfo else t.tz_localize("UTC")
        out.append(
            PumpMatch(
                event_id=event_id,
                pump_ts_utc=row["ts_utc"].isoformat(),
                pump_carbs_g=float(row["carbs_g"]),
                minutes=round((row["ts_utc"] - t).total_seconds() / 60.0, 1),
            )
        )
    return out
