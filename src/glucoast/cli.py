"""Command line: glucoast doctor | run | match | report | show | correct | add-missing."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import estimators as est
from .capture import FolderSource
from .config import load_settings
from .pipeline import match_store_to_pump, run
from .preprocess import OpenCVPeopleDetector
from .scoring import build_report
from .store import Store


def _backends(arg: str) -> list[str]:
    names = [b.strip() for b in arg.split(",") if b.strip()]
    for n in names:
        if n not in est.BACKENDS:
            raise SystemExit(f"unknown backend {n!r}; choose from {', '.join(sorted(est.BACKENDS))}")
    return names


def cmd_doctor(args, settings) -> int:
    ok = True
    print(f"data dir:   {settings.data_dir.resolve()}")
    grid = settings.grid_path
    if grid and grid.exists():
        print(f"grid:       {grid} (found)")
    else:
        ok = False
        print(f"grid:       {grid or 'GLUCOAST_GRID_PATH not set'} (missing)")
    try:
        OpenCVPeopleDetector()
        print("people check: ready")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"people check: NOT ready ({exc})")
    for name in _backends(args.backends):
        e = est.make(name)
        problem = e.check()
        print(f"{name:7s} {e.model}: {'ready' if not problem else problem}")
        ok = ok and problem is None
    return 0 if ok else 1


def cmd_run(args, settings) -> int:
    names = _backends(args.backends)
    estimators = [est.make(n) for n in names]
    problems = {e.backend: e.check() for e in estimators}
    bad = {k: v for k, v in problems.items() if v}
    if bad:
        for k, v in bad.items():
            print(f"{k}: {v}", file=sys.stderr)
        if not args.skip_unready:
            print("Fix the above, or pass --skip-unready to run the ready models only.", file=sys.stderr)
            return 1
        estimators = [e for e in estimators if e.backend not in bad]
        if not estimators:
            return 1
    detector = OpenCVPeopleDetector()  # never optional outside tests
    store = Store(settings.db_path)
    source = FolderSource(Path(args.photos), default_tz=settings.photo_tz)
    summary = run(
        source, estimators, store, settings.frames_dir, settings.person_id, detector,
        gap_minutes=args.gap_minutes, limit=args.limit,
    )
    print(
        f"\nmeals: {summary.meals_seen}, no usable photo: {summary.meals_skipped_no_frame}, "
        f"estimates written: {summary.estimates_written}, already done: {summary.estimates_skipped_existing}"
    )
    if summary.photos_without_exif_time:
        n = len(summary.photos_without_exif_time)
        print(
            f"warning: {n} photo(s) had no capture time, so the file's modified time was used. "
            "If they were copied off the phone, that is probably the copy time and their pump "
            "matches will be wrong. Re-export them with their original data (see README)."
        )
        for path in summary.photos_without_exif_time[:5]:
            print(f"  {path}")
    if summary.dropped_photos:
        print(f"photos dropped: {len(summary.dropped_photos)} (people, blur or unreadable)")
    for line in summary.estimate_errors:
        print(f"  error {line}")
    if settings.grid_path and settings.grid_path.exists():
        meals, matched = match_store_to_pump(store, settings.grid_path, window_min=args.window)
        print(f"pump matches: {matched} of {meals} meals within {args.window:g} min")
    return 0


def cmd_match(args, settings) -> int:
    if not settings.grid_path or not settings.grid_path.exists():
        print("GLUCOAST_GRID_PATH is not set or the file is missing", file=sys.stderr)
        return 1
    store = Store(settings.db_path)
    meals, matched = match_store_to_pump(store, settings.grid_path, window_min=args.window)
    print(f"pump matches: {matched} of {meals} meals within {args.window:g} min")
    return 0


def cmd_report(args, settings) -> int:
    store = Store(settings.db_path)
    report = build_report(store, truth=args.truth)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = report.write(settings.reports_dir / stamp)
    print(report.to_markdown())
    print(f"saved: {path} (plus CSVs beside it)")
    return 0


def cmd_show(args, settings) -> int:
    """Print one meal's estimates with item ids, for corrections."""
    store = Store(settings.db_path)
    events = store.events()
    if args.event:
        events = [e for e in events if e["event_id"].startswith(args.event)]
    else:
        events = events[-1:]
    for e in events:
        print(f"meal {e['event_id']}  {e['time_utc']}  pump {e['pump_carbs_g']}  frame {e['frame_path']}")
        rows = store.conn.execute(
            "SELECT * FROM meal_estimates WHERE event_id=? ORDER BY backend", (e["event_id"],)
        ).fetchall()
        for m in rows:
            if m["error"]:
                print(f"  {m['backend']:6s} error: {m['error']}")
                continue
            print(f"  {m['backend']:6s} {m['point_g']} g ({m['low_g']}-{m['high_g']})  estimate {m['estimate_id']}")
            for it in store.conn.execute(
                "SELECT * FROM estimate_items WHERE estimate_id=? ORDER BY position", (m["estimate_id"],)
            ):
                print(
                    f"      {it['item_id'][:12]}  {it['name']}: {it['weight_g']:g} g at "
                    f"{it['carb_pct']:g}% = {it['carbs_g']:g} g"
                )
    return 0


def _resolve(store: Store, table: str, col: str, prefix: str) -> str:
    rows = store.conn.execute(f"SELECT {col} FROM {table} WHERE {col} LIKE ?", (prefix + "%",)).fetchall()
    if len(rows) != 1:
        raise SystemExit(f"{prefix!r} matches {len(rows)} rows in {table}; give more characters")
    return rows[0][0]


def cmd_correct(args, settings) -> int:
    store = Store(settings.db_path)
    item_id = _resolve(store, "estimate_items", "item_id", args.item)
    cid = store.add_correction(item_id, args.field, args.value, who=args.who, via="cli")
    print(f"saved correction {cid[:12]}")
    return 0


def cmd_add_missing(args, settings) -> int:
    store = Store(settings.db_path)
    estimate_id = _resolve(store, "meal_estimates", "estimate_id", args.estimate)
    cid = store.add_missing_item(estimate_id, args.name, args.weight_g, args.carb_pct, who=args.who)
    print(f"saved missing item {cid[:12]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="glucoast", description=__doc__)
    p.add_argument("--env", help="env file to load (default .env)")
    sub = p.add_subparsers(dest="cmd", required=True)
    all_backends = ",".join(est.DEFAULT_BACKENDS)

    d = sub.add_parser("doctor", help="check keys, Ollama, the grid and the people check")
    d.add_argument("--backends", default=all_backends)
    d.set_defaults(fn=cmd_doctor)

    r = sub.add_parser("run", help="estimate every meal in a photo folder with every model")
    r.add_argument("photos", help="folder of meal photos copied off the phone")
    r.add_argument("--backends", default=all_backends, help=f"comma list (default {all_backends})")
    r.add_argument("--gap-minutes", type=float, default=10, help="new meal after this gap")
    r.add_argument("--window", type=float, default=30, help="pump match window in minutes")
    r.add_argument("--limit", type=int, help="only the first N meals (for a trial run)")
    r.add_argument("--skip-unready", action="store_true", help="run the ready models only")
    r.set_defaults(fn=cmd_run)

    m = sub.add_parser("match", help="re-match stored meals to pump carb entries")
    m.add_argument("--window", type=float, default=30)
    m.set_defaults(fn=cmd_match)

    rp = sub.add_parser("report", help="per-model and per-item error report")
    rp.add_argument("--truth", choices=["pump", "confirmed"], default="pump")
    rp.set_defaults(fn=cmd_report)

    s = sub.add_parser("show", help="show a meal's estimates with item ids (default: latest)")
    s.add_argument("event", nargs="?", help="event id or its first characters")
    s.set_defaults(fn=cmd_show)

    c = sub.add_parser("correct", help="fix one field of one item a model gave")
    c.add_argument("item", help="item id or its first characters (see `glucoast show`)")
    c.add_argument("field", choices=["name", "weight_g", "carb_pct", "carbs_g", "invented"])
    c.add_argument("value", nargs="?", help="the right value (omit for invented)")
    c.add_argument("--who")
    c.set_defaults(fn=cmd_correct)

    a = sub.add_parser("add-missing", help="record a food a model missed")
    a.add_argument("estimate", help="estimate id or its first characters")
    a.add_argument("name")
    a.add_argument("weight_g", type=float)
    a.add_argument("carb_pct", type=float)
    a.add_argument("--who")
    a.set_defaults(fn=cmd_add_missing)

    args = p.parse_args(argv)
    settings = load_settings(args.env)
    return args.fn(args, settings)


if __name__ == "__main__":
    raise SystemExit(main())
