"""A folder of photos copied off the phone (Phase 0)."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image

from ..schema import Photo
from .base import CaptureSource

try:  # iPhone photos are often HEIC
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # pragma: no cover
    pass

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}

_EXIF_IFD = 0x8769
_DATETIME_ORIGINAL = 36867
_OFFSET_TIME_ORIGINAL = 36881
_DATETIME = 306
_MODEL = 272


def _parse_offset(raw: str | None) -> timezone | None:
    if not raw:
        return None
    raw = raw.strip()
    try:
        sign = -1 if raw.startswith("-") else 1
        hh, mm = raw.lstrip("+-").split(":")
        return timezone(sign * timedelta(hours=int(hh), minutes=int(mm)))
    except (ValueError, TypeError):
        return None


def photo_time_utc(path: Path, default_tz: str) -> tuple[datetime, str | None, str]:
    """When the photo was taken (UTC), the camera model if known, and where the
    time came from ("exif" or "file").

    Uses EXIF DateTimeOriginal (with OffsetTimeOriginal when present, else
    default_tz). Falls back to the file's modified time.
    """
    device = None
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            device = exif.get(_MODEL)
            sub = exif.get_ifd(_EXIF_IFD) if exif else {}
            raw = sub.get(_DATETIME_ORIGINAL) or exif.get(_DATETIME)
            offset = _parse_offset(sub.get(_OFFSET_TIME_ORIGINAL))
        if raw:
            naive = datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S")
            tz = offset or ZoneInfo(default_tz)
            return naive.replace(tzinfo=tz).astimezone(timezone.utc), device, "exif"
    except (OSError, ValueError):
        pass
    # A copied file's modified time is often the copy time, not the meal time.
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return mtime, device, "file"


class FolderSource(CaptureSource):
    name = "folder"

    def __init__(self, folder: Path, default_tz: str = "America/New_York", recursive: bool = True):
        self.folder = Path(folder).expanduser()
        self.default_tz = default_tz
        self.recursive = recursive

    def photos(self) -> Iterable[Photo]:
        if not self.folder.is_dir():
            raise FileNotFoundError(f"photo folder not found: {self.folder}")
        pattern = "**/*" if self.recursive else "*"
        for path in sorted(self.folder.glob(pattern)):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                taken, device, time_from = photo_time_utc(path, self.default_tz)
                yield Photo(path=path, taken_at_utc=taken, source=self.name, device=device,
                            time_from=time_from)


