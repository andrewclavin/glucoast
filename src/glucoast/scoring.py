"""Score every model's estimates against logged carbs.

Truth is the matched pump carb entry by default, or the confirmed total once
meals are confirmed. Read-only: this describes past estimates, nothing else.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .store import Store


def estimates_frame(store: Store, truth: str = "pump") -> pd.DataFrame:
    """One row per successful estimate on a meal that has a truth value."""
    truth_col = {"pump": "e.pump_carbs_g", "confirmed": "e.confirmed_carbs_g"}[truth]
    df = store.query_df(
        f"""SELECT m.estimate_id, m.event_id, m.backend, m.model, m.prompt_version,
                   m.low_g, m.high_g, m.point_g, m.tags_json, m.flags_json,
                   m.input_tokens, m.output_tokens, m.cost_usd, m.latency_ms, m.ran_locally,
                   e.time_utc, e.capture_source, {truth_col} AS truth_g
            FROM meal_estimates m JOIN meal_events e USING (event_id)
            WHERE m.error IS NULL AND {truth_col} IS NOT NULL"""
    )
    if df.empty:
        return df
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
    df["err_g"] = df["point_g"] - df["truth_g"]
    df["abs_err_g"] = df["err_g"].abs()
    df["pct_err"] = np.where(df["truth_g"] > 0, df["abs_err_g"] / df["truth_g"] * 100, np.nan)
    df["in_range"] = (df["truth_g"] >= df["low_g"]) & (df["truth_g"] <= df["high_g"])
    df["within_10g"] = df["abs_err_g"] <= 10
    df["week"] = (
        df["time_utc"].dt.tz_convert(None).dt.to_period("W-SUN").dt.start_time.dt.date.astype(str)
    )
    df["tags"] = df["tags_json"].map(json.loads)
    return df


def _summary(g: pd.DataFrame) -> dict:
    return (
        {
            "meals": int(len(g)),
            "mae_g": round(g["abs_err_g"].mean(), 1),
            "median_abs_err_g": round(g["abs_err_g"].median(), 1),
            "bias_g": round(g["err_g"].mean(), 1),
            "mape_pct": round(g["pct_err"].mean(), 1),
            "within_10g_pct": round(g["within_10g"].mean() * 100, 0),
            "range_covers_pct": round(g["in_range"].mean() * 100, 0),
            "median_latency_s": round(g["latency_ms"].median() / 1000, 1),
            "cost_usd": round(g["cost_usd"].sum(min_count=1), 4) if g["cost_usd"].notna().any() else None,
        }
    )


def per_model(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    rows = [
        {"backend": b, "model": m, "prompt_version": v, **_summary(g)}
        for (b, m, v), g in df.groupby(["backend", "model", "prompt_version"])
    ]
    return pd.DataFrame(rows).sort_values("mae_g").reset_index(drop=True)


def per_model_by_week(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    out = (
        df.groupby(["week", "backend"])
        .agg(meals=("abs_err_g", "size"), mae_g=("abs_err_g", "mean"), bias_g=("err_g", "mean"))
        .round(1)
        .reset_index()
    )
    return out.sort_values(["week", "backend"])


def per_model_by_tag(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    exploded = df.explode("tags").dropna(subset=["tags"])
    if exploded.empty:
        return pd.DataFrame()
    out = (
        exploded.groupby(["tags", "backend"])
        .agg(meals=("abs_err_g", "size"), mae_g=("abs_err_g", "mean"), bias_g=("err_g", "mean"))
        .round(1)
        .reset_index()
        .rename(columns={"tags": "tag"})
    )
    return out.sort_values(["tag", "mae_g"])


def error_rates(store: Store) -> pd.DataFrame:
    """How often each backend failed to return a usable estimate."""
    df = store.query_df(
        """SELECT backend, model, COUNT(*) AS calls,
                  SUM(error IS NOT NULL) AS failed,
                  SUM(COALESCE(error LIKE 'parse:%', 0)) AS parse_failed,
                  SUM(flags_json != '[]') AS arithmetic_flagged
           FROM meal_estimates GROUP BY backend, model"""
    )
    return df


def item_errors(store: Store) -> pd.DataFrame:
    """Per-item error from corrections: what the model said vs the fix.

    One row per correction, with numeric differences where the field is a number.
    """
    df = store.query_df(
        """SELECT c.field, c.old_value, c.new_value, c.at_utc, c.via,
                  i.name AS item_name, m.backend, m.model, m.prompt_version, e.time_utc
           FROM item_corrections c
           JOIN meal_estimates m ON m.estimate_id = c.estimate_id
           JOIN meal_events e ON e.event_id = m.event_id
           LEFT JOIN estimate_items i ON i.item_id = c.item_id"""
    )
    if df.empty:
        return df
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
    df["week"] = df["time_utc"].dt.tz_convert(None).dt.to_period("W-SUN").dt.start_time.dt.date.astype(str)

    def carbs_delta(row) -> float | None:
        if row["field"] in ("weight_g", "carb_pct", "carbs_g"):
            try:
                return float(row["old_value"]) - float(row["new_value"])
            except (TypeError, ValueError):
                return None
        if row["field"] == "missing":
            return -float(json.loads(row["new_value"])["carbs_g"])
        return None

    df["model_minus_fix"] = df.apply(carbs_delta, axis=1)
    missing = df["field"] == "missing"
    df.loc[missing, "item_name"] = df.loc[missing, "new_value"].map(lambda v: json.loads(v)["name"])
    return df


def item_error_summary(items: pd.DataFrame) -> pd.DataFrame:
    """Per backend and kind of miss: count, mean and mean absolute error."""
    if items.empty:
        return pd.DataFrame()
    return (
        items.groupby(["backend", "field"])
        .agg(
            corrections=("field", "size"),
            mean_model_minus_fix=("model_minus_fix", "mean"),
            mean_abs=("model_minus_fix", lambda s: s.abs().mean()),
        )
        .round(1)
        .reset_index()
    )


def item_error_by_week(items: pd.DataFrame) -> pd.DataFrame:
    if items.empty:
        return pd.DataFrame()
    return (
        items.groupby(["week", "backend", "field"])
        .agg(corrections=("field", "size"), mean_abs=("model_minus_fix", lambda s: s.abs().mean()))
        .round(1)
        .reset_index()
    )


def item_inventory(store: Store) -> pd.DataFrame:
    """What each model tends to see: the foods it names most, with mean weight and carbs."""
    df = store.query_df(
        """SELECT m.backend, lower(i.name) AS item, COUNT(*) AS times,
                  ROUND(AVG(i.weight_g), 0) AS mean_weight_g,
                  ROUND(AVG(i.carb_pct), 1) AS mean_carb_pct,
                  ROUND(AVG(i.carbs_g), 1) AS mean_carbs_g
           FROM estimate_items i JOIN meal_estimates m USING (estimate_id)
           GROUP BY m.backend, lower(i.name)
           ORDER BY m.backend, times DESC"""
    )
    return df.groupby("backend").head(15).reset_index(drop=True) if not df.empty else df


@dataclass
class Report:
    truth: str
    meals_total: int
    meals_matched: int
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)

    def to_markdown(self) -> str:
        lines = [
            "# glucoast carb estimate report",
            "",
            f"Truth: **{self.truth}** carbs. Meals stored: {self.meals_total}; "
            f"meals with a truth value: {self.meals_matched}.",
            "",
            "Read-only look back at how far each model's estimate was from the logged carbs. "
            "Not dosing advice.",
        ]
        titles = {
            "per_model": "Per model",
            "by_week": "Per model over time (week starting)",
            "by_tag": "Per model by meal tag",
            "errors": "Failed calls and flagged arithmetic",
            "item_summary": "Per-item error from corrections",
            "item_by_week": "Per-item error over time",
            "inventory": "Foods each model names most",
        }
        for key, title in titles.items():
            t = self.tables.get(key)
            lines += ["", f"## {title}", ""]
            if t is None or t.empty:
                lines.append("_No data yet._")
            else:
                lines.append(_md_table(t))
        return "\n".join(lines) + "\n"

    def write(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        for key, t in self.tables.items():
            if t is not None and not t.empty:
                t.to_csv(out_dir / f"{key}.csv", index=False)
        path = out_dir / "report.md"
        path.write_text(self.to_markdown())
        return path


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for rec in df.itertuples(index=False):
        rows.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in rec) + " |")
    return "\n".join(rows)


def build_report(store: Store, truth: str = "pump") -> Report:
    df = estimates_frame(store, truth)
    items = item_errors(store)
    events = store.events()
    matched = sum(
        1 for e in events if (e["pump_carbs_g"] if truth == "pump" else e["confirmed_carbs_g"]) is not None
    )
    return Report(
        truth=truth,
        meals_total=len(events),
        meals_matched=matched,
        tables={
            "per_model": per_model(df),
            "by_week": per_model_by_week(df),
            "by_tag": per_model_by_tag(df),
            "errors": error_rates(store),
            "item_summary": item_error_summary(items),
            "item_by_week": item_error_by_week(items),
            "inventory": item_inventory(store),
            "estimates": df.drop(columns=["tags"], errors="ignore") if not df.empty else df,
        },
    )
