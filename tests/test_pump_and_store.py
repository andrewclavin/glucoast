from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from glucoast.pump import match_meals, pump_entries_from_grid
from glucoast.schema import Estimate, EstimateItem, EstimatorResult, Frame, Meal, Photo
from glucoast.store import Store

UTC = timezone.utc
T = datetime(2026, 11, 2, 17, 0, tzinfo=UTC)


def entries(*pairs):
    return pd.DataFrame({"ts_utc": pd.to_datetime([p[0] for p in pairs], utc=True),
                         "carbs_g": [p[1] for p in pairs]})


def test_entries_from_grid_keeps_only_carb_rows(synthetic_grid):
    g = synthetic_grid.copy()
    g.loc[10, "carbs_g"] = 40
    g.loc[11, "carbs_g"] = 0
    e = pump_entries_from_grid(g)
    assert list(e["carbs_g"]) == [40]
    with pytest.raises(KeyError):
        pump_entries_from_grid(g.drop(columns=["carbs_g"]))


def test_match_nearest_within_window_one_to_one():
    e = entries((T + timedelta(minutes=10), 45), (T + timedelta(minutes=50), 20), (T - timedelta(minutes=5), 30))
    meals = [("a", T), ("b", T + timedelta(minutes=12)), ("c", T + timedelta(hours=5))]
    got = {m.event_id: m for m in match_meals(meals, e, window_min=30)}
    assert got["b"].pump_carbs_g == 45 and got["b"].minutes == -2.0
    assert got["a"].pump_carbs_g == 30 and got["a"].minutes == -5.0
    assert "c" not in got


def test_match_respects_window_edge():
    e = entries((T + timedelta(minutes=31), 45))
    assert match_meals([("a", T)], e, window_min=30) == []


def _meal(sha="abc"):
    frame = Frame(b"jpeg", sha, original_path=__import__("pathlib").Path("/x.jpg"), sharpness=50, width=10, height=10)
    return Meal(taken_at_utc=T, source="folder", photos=[Photo(frame.original_path, T, "folder")], frame=frame)


def _result(point=50.0, error=None):
    est = None if error else Estimate(
        items=[EstimateItem("pasta", 200, 25, point)], low_g=point - 10, high_g=point + 10,
        point_g=point, tags=["pasta"], confidence_note="")
    return EstimatorResult("fake", "fake-1", "v1", est, "{}", 1200, 100, 20, None, True, error)


def test_store_dedupes_meals_and_keeps_estimates_append_only():
    s = Store(":memory:")
    e1 = s.add_meal(_meal(), "p1", None)
    assert s.add_meal(_meal(), "p1", None) == e1
    s.add_estimate(e1, _result(error="parse: bad"))
    assert not s.has_estimate(e1, "fake", "fake-1", "v1")  # failures are retried
    est_id = s.add_estimate(e1, _result())
    assert s.has_estimate(e1, "fake", "fake-1", "v1")
    item = s.conn.execute("SELECT * FROM estimate_items WHERE estimate_id=?", (est_id,)).fetchone()

    s.add_correction(item["item_id"], "weight_g", 150, who="parent", via="tap")
    s.add_missing_item(est_id, "juice", 120, 10)
    # the model's own row is untouched
    after = s.conn.execute("SELECT * FROM estimate_items WHERE item_id=?", (item["item_id"],)).fetchone()
    assert after["weight_g"] == 200
    rows = s.conn.execute("SELECT field, old_value, new_value FROM item_corrections ORDER BY field").fetchall()
    assert [r["field"] for r in rows] == ["missing", "weight_g"]
    assert rows[1]["old_value"] == "200.0" and rows[1]["new_value"] == "150"
    with pytest.raises(ValueError):
        s.add_correction(item["item_id"], "nonsense", 1)
