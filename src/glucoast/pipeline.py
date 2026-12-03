"""Phase 0 run: photos -> meals -> clean frames -> every model -> the store."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .capture import CaptureSource, group_into_meals
from .estimators import Estimator
from .preprocess import PeopleDetector, build_meal
from .prompt import PROMPT_VERSION
from .pump import load_pump_entries, match_meals, pump_entries_from_grid
from .store import Store


@dataclass
class RunSummary:
    meals_seen: int = 0
    meals_skipped_no_frame: int = 0
    estimates_written: int = 0
    estimates_skipped_existing: int = 0
    estimate_errors: list[str] = field(default_factory=list)
    dropped_photos: list[tuple[str, str]] = field(default_factory=list)
    photos_without_exif_time: list[str] = field(default_factory=list)


def run(
    source: CaptureSource,
    estimators: Iterable[Estimator],
    store: Store,
    frames_dir: Path,
    person_id: str,
    detector: PeopleDetector | None,
    gap_minutes: float = 10,
    limit: int | None = None,
    log: Callable[[str], None] = print,
) -> RunSummary:
    estimators = list(estimators)
    summary = RunSummary()
    frames_dir.mkdir(parents=True, exist_ok=True)
    photos = list(source.photos())
    summary.photos_without_exif_time = [str(p.path) for p in photos if p.time_from != "exif"]
    groups = group_into_meals(photos, gap_minutes=gap_minutes)
    if limit:
        groups = groups[:limit]

    for group in groups:
        summary.meals_seen += 1
        meal = build_meal(group, detector)
        summary.dropped_photos += [(str(p), r) for p, r in meal.dropped]
        when = meal.taken_at_utc.isoformat(timespec="minutes")
        if meal.frame is None:
            summary.meals_skipped_no_frame += 1
            log(f"{when}  skipped: no usable photo ({len(meal.dropped)} dropped)")
            continue

        frame_path = frames_dir / f"{meal.frame.sha256[:16]}.jpg"
        if not frame_path.exists():
            frame_path.write_bytes(meal.frame.jpeg_bytes)
        event_id = store.add_meal(meal, person_id, frame_path)

        todo = [
            e for e in estimators
            if not store.has_estimate(event_id, e.backend, e.model, PROMPT_VERSION)
        ]
        summary.estimates_skipped_existing += len(estimators) - len(todo)
        if not todo:
            log(f"{when}  already estimated by all models")
            continue

        # Every model gets the same frame and prompt, in parallel.
        with ThreadPoolExecutor(max_workers=len(todo)) as pool:
            results = list(pool.map(lambda e: e.run(meal.frame), todo))
        parts = []
        for r in results:
            store.add_estimate(event_id, r)
            summary.estimates_written += 1
            if r.estimate:
                parts.append(f"{r.backend} {r.estimate.point_g:g} g ({r.latency_ms / 1000:.1f}s)")
            else:
                parts.append(f"{r.backend} failed")
                summary.estimate_errors.append(f"{when} {r.backend}: {r.error}")
        log(f"{when}  " + ", ".join(parts))
    return summary


def match_store_to_pump(
    store: Store,
    grid_path: Path | None = None,
    grid=None,
    window_min: float = 30.0,
) -> tuple[int, int]:
    """Attach the nearest pump carb entry within window_min to each meal.

    Returns (meals, matched). Re-running recomputes every match.
    """
    entries = load_pump_entries(grid_path) if grid is None else pump_entries_from_grid(grid)
    events = store.events()
    import pandas as pd

    meals = [(e["event_id"], pd.Timestamp(e["time_utc"]).to_pydatetime()) for e in events]
    matches = {m.event_id: m for m in match_meals(meals, entries, window_min)}
    for e in events:
        m = matches.get(e["event_id"])
        if m:
            store.set_pump_match(e["event_id"], m.pump_ts_utc, m.pump_carbs_g, m.minutes)
        else:
            store.set_pump_match(e["event_id"], None, None, None)
    return len(events), len(matches)
