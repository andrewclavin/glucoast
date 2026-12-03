"""End to end on synthetic photos and a synthetic grid, with fake models."""

from datetime import datetime, timedelta

import pandas as pd

from glucoast.capture import FolderSource
from glucoast.estimators.fake import FakeEstimator
from glucoast.pipeline import match_store_to_pump, run
from glucoast.scoring import build_report
from glucoast.store import Store

T0 = datetime(2026, 11, 2, 12, 0)  # local, -05:00 -> 17:00 UTC


class Named(FakeEstimator):
    def __init__(self, backend, items):
        super().__init__(model=f"{backend}-fake", items=items)
        self.backend = backend


def test_run_match_report(plate_factory, tmp_path, no_people, synthetic_grid):
    photo_dir = plate_factory("m1a.jpg", T0, seed=1).parent
    plate_factory("m1b.jpg", T0 + timedelta(minutes=1), seed=2)
    plate_factory("m2.jpg", T0 + timedelta(days=1, hours=2), seed=3)
    plate_factory("m3.jpg", T0 + timedelta(days=1, hours=8), seed=4)  # no pump entry nearby

    grid = synthetic_grid.copy()
    grid["ts_utc"] = pd.to_datetime(grid["ts_utc"], utc=True)
    def set_carbs(ts, g):
        grid.loc[grid["ts_utc"] == pd.Timestamp(ts, tz="UTC"), "carbs_g"] = g
    set_carbs("2026-11-02 17:10", 60)
    set_carbs("2026-11-03 19:00", 40)

    good = Named("claude", [{"name": "pasta", "weight_g": 200, "carb_pct": 30, "carbs_g": 60}])
    low = Named("gpt", [{"name": "pasta", "weight_g": 100, "carb_pct": 30, "carbs_g": 30}])
    broken = FakeEstimator(text="sorry, can't help")
    broken.backend = "meta"

    store = Store(tmp_path / "data" / "g.sqlite")
    summary = run(FolderSource(photo_dir), [good, low, broken], store, tmp_path / "data" / "frames",
                  "p1", no_people, log=lambda s: None)
    assert summary.meals_seen == 3
    assert summary.estimates_written == 9
    assert len(summary.estimate_errors) == 3
    assert summary.photos_without_exif_time == []

    # Re-running skips successful estimates and retries failures only.
    again = run(FolderSource(photo_dir), [good, low, broken], store, tmp_path / "data" / "frames",
                "p1", no_people, log=lambda s: None)
    assert again.estimates_skipped_existing == 6 and again.estimates_written == 3
    assert good.calls == 3

    meals, matched = match_store_to_pump(store, grid=grid, window_min=30)
    assert (meals, matched) == (3, 2)

    # One correction so the per-item tables have data.
    est = store.conn.execute("SELECT estimate_id FROM meal_estimates WHERE backend='gpt' LIMIT 1").fetchone()
    item = store.conn.execute("SELECT item_id FROM estimate_items WHERE estimate_id=?", (est[0],)).fetchone()
    store.add_correction(item[0], "weight_g", 200)

    report = build_report(store, truth="pump")
    pm = report.tables["per_model"].set_index("backend")
    assert set(pm.index) == {"claude", "gpt"}
    assert pm.loc["claude", "mae_g"] < pm.loc["gpt", "mae_g"]
    assert pm.loc["claude", "meals"] == 2
    assert pm.loc["gpt", "bias_g"] < 0
    assert not report.tables["item_summary"].empty
    errs = report.tables["errors"].set_index("backend")
    assert errs.loc["meta", "parse_failed"] == 6

    path = report.write(tmp_path / "data" / "reports" / "t")
    text = path.read_text()
    assert "Per model" in text and "claude" in text
    assert (path.parent / "per_model.csv").exists()
