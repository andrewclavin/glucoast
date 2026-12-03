"""Capture sources: where meal photos come from.

Every source yields Photo objects (path, UTC time, source name). Grouping into
meals, frame picking and cleaning happen after this, the same for every source,
so a new source (the glasses toolkit, the phone camera, another camera) only
has to implement CaptureSource.
"""

from .base import CaptureSource, group_into_meals
from .folder import FolderSource

SOURCES: dict[str, type[CaptureSource]] = {"folder": FolderSource}

__all__ = ["CaptureSource", "FolderSource", "SOURCES", "group_into_meals"]
