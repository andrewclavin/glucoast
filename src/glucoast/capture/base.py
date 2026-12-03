from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from datetime import timedelta

from ..schema import Photo


class CaptureSource(ABC):
    """One place meal photos come from."""

    name: str = "base"

    @abstractmethod
    def photos(self) -> Iterable[Photo]:
        """Yield every photo this source has, in any order."""


def group_into_meals(photos: Iterable[Photo], gap_minutes: float = 10) -> list[list[Photo]]:
    """Split photos into meals: a new meal starts after a gap longer than gap_minutes.

    Photos from different sources are never grouped together.
    """
    by_source: dict[str, list[Photo]] = {}
    for p in photos:
        by_source.setdefault(p.source, []).append(p)

    gap = timedelta(minutes=gap_minutes)
    groups: list[list[Photo]] = []
    for plist in by_source.values():
        plist.sort(key=lambda p: p.taken_at_utc)
        current: list[Photo] = []
        for p in plist:
            if current and p.taken_at_utc - current[-1].taken_at_utc > gap:
                groups.append(current)
                current = []
            current.append(p)
        if current:
            groups.append(current)
    groups.sort(key=lambda g: g[0].taken_at_utc)
    return groups
