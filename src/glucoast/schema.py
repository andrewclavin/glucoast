"""Plain data types shared by capture sources, estimators, the store and scoring.

These are deliberately framework-free so the later iPhone app (or a port of it)
can mirror them one for one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class Photo:
    """One raw image from a capture source, before any processing."""

    path: Path
    taken_at_utc: datetime  # timezone-aware, UTC
    source: str  # capture source name, e.g. "folder", later "vanguard"
    device: str | None = None
    time_from: str = "exif"  # "exif", or "file" when only the file's modified time was available


@dataclass
class Frame:
    """A cleaned frame ready to send to a model: metadata stripped, no people."""

    jpeg_bytes: bytes
    sha256: str  # hash of the original file, used as the image ref
    original_path: Path
    sharpness: float
    width: int
    height: int


@dataclass
class Meal:
    """A group of photos taken together, reduced to the frame we send."""

    taken_at_utc: datetime
    source: str
    photos: list[Photo]
    frame: Frame | None  # None when every photo was dropped (people, blur)
    dropped: list[tuple[Path, str]] = field(default_factory=list)  # (path, reason)


@dataclass
class EstimateItem:
    name: str
    weight_g: float
    carb_pct: float  # grams of carbs per 100 g of food
    carbs_g: float
    density_source: str = "model"  # later: "usda" etc.


@dataclass
class Estimate:
    """What one backend said about one meal, normalised to the prompt schema."""

    items: list[EstimateItem]
    low_g: float
    high_g: float
    point_g: float  # always the sum of item carbs
    tags: list[str]
    confidence_note: str
    model_total_g: float | None = None  # what the model wrote as its total, if any
    arithmetic_flags: list[str] = field(default_factory=list)


@dataclass
class EstimatorResult:
    """One call to one backend: the estimate (or error) plus run metadata."""

    backend: str
    model: str
    prompt_version: str
    estimate: Estimate | None
    raw_text: str
    latency_ms: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    ran_locally: bool = False
    error: str | None = None
