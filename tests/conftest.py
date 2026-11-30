"""Synthetic fixtures only: generated plates, a made-up grid. No real data."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw, ImageFilter


def make_plate(path: Path, taken: datetime | None, blur: float = 0, seed: int = 0,
               gps: bool = True, offset: str | None = "-05:00") -> Path:
    """Draw a fake plate of food and save it with EXIF time (and fake GPS)."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (900, 700), (235, 230, 220))
    d = ImageDraw.Draw(img)
    d.ellipse((150, 100, 750, 650), fill=(250, 250, 250), outline=(180, 180, 180), width=6)
    for _ in range(40):
        x, y = rng.integers(250, 650), rng.integers(200, 550)
        r = int(rng.integers(8, 30))
        color = tuple(int(c) for c in rng.integers(60, 230, 3))
        d.ellipse((x - r, y - r, x + r, y + r), fill=color)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    exif = Image.Exif()
    exif[272] = "Synthetic Cam"
    if taken is not None:
        sub = exif.get_ifd(0x8769)
        sub[36867] = taken.strftime("%Y:%m:%d %H:%M:%S")
        if offset:
            sub[36881] = offset
    if gps:
        g = exif.get_ifd(0x8825)
        g[1] = "N"
        g[2] = (40.0, 44.0, 55.0)
    img.save(path, "JPEG", exif=exif.tobytes())
    return path


@pytest.fixture
def plate_factory(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()

    def _make(name: str, taken: datetime | None, **kw) -> Path:
        return make_plate(photos / name, taken, **kw)
    return _make


@pytest.fixture
def synthetic_grid() -> pd.DataFrame:
    ts = pd.date_range("2026-11-01 00:00", periods=12 * 24 * 3, freq="5min", tz="UTC")
    grid = pd.DataFrame({"ts_utc": ts, "carbs_g": np.nan, "cgm_mgdl": 120.0})
    return grid


class NoPeople:
    def has_people(self, rgb):
        return False


@pytest.fixture
def no_people():
    return NoPeople()
