"""Turn a group of photos into one clean frame: sharpest, no people, no metadata."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image, ImageOps

from .schema import Frame, Meal, Photo

MAX_SIDE = 1568  # long side sent to models; keeps cost down, detail is enough
MIN_SHARPNESS = 15.0  # Laplacian variance below this is treated as too blurry


class PeopleDetector(Protocol):
    def has_people(self, rgb: np.ndarray) -> bool: ...


class OpenCVPeopleDetector:
    """Face check (frontal, and profile facing either way) with OpenCV's bundled
    models. Tuned to be cautious: a false positive only drops a frame, a miss
    sends a person to a model.

    OpenCV's whole-body (HOG) detector was tried and left out: on plates of food
    it fired on most frames. Hands and arms at the table aren't flagged.
    """

    def __init__(self) -> None:
        import cv2

        self.cv2 = cv2
        base = cv2.data.haarcascades
        self.frontal = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
        self.profile = cv2.CascadeClassifier(base + "haarcascade_profileface.xml")
        if self.frontal.empty() or self.profile.empty():
            raise RuntimeError("OpenCV face models missing; install opencv-python-headless<5")

    def has_people(self, rgb: np.ndarray) -> bool:
        cv2 = self.cv2
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        scale = 800 / max(h, w) if max(h, w) > 800 else 1.0
        if scale != 1.0:
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)))
        gray = cv2.equalizeHist(gray)
        min_face = max(24, int(min(gray.shape) * 0.06))
        for cascade in (self.frontal, self.profile):
            faces = cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=6, minSize=(min_face, min_face)
            )
            if len(faces):
                return True
        flipped = cv2.flip(gray, 1)  # profile cascade only finds one side
        return len(self.profile.detectMultiScale(flipped, 1.1, 6, minSize=(min_face, min_face))) > 0


def sharpness(rgb: np.ndarray) -> float:
    """Variance of the Laplacian on a grayscale copy: higher is sharper."""
    gray = rgb.astype(np.float32).mean(axis=2)
    lap = (
        -4 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(lap.var())


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)  # apply rotation before metadata is dropped
        return im.convert("RGB")


def clean_jpeg(img: Image.Image, max_side: int = MAX_SIDE) -> bytes:
    """Re-encode pixels only: no EXIF, GPS, XMP, ICC or maker notes survive."""
    img = img.copy()
    img.thumbnail((max_side, max_side))
    bare = Image.new("RGB", img.size)
    bare.paste(img)
    buf = io.BytesIO()
    bare.save(buf, format="JPEG", quality=90, optimize=True)
    return buf.getvalue()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_meal(
    photos: list[Photo],
    detector: PeopleDetector | None,
    min_sharpness: float = MIN_SHARPNESS,
) -> Meal:
    """Pick the sharpest photo in the group with no people in it.

    detector=None is only for tests on synthetic images; the CLI always passes one.
    """
    candidates: list[tuple[float, Photo, Image.Image]] = []
    dropped: list[tuple[Path, str]] = []
    for p in photos:
        try:
            img = load_rgb(p.path)
        except OSError as exc:
            dropped.append((p.path, f"unreadable: {exc}"))
            continue
        small = img.copy()
        small.thumbnail((1024, 1024))
        arr = np.asarray(small)
        if detector is not None and detector.has_people(arr):
            dropped.append((p.path, "person or face detected"))
            continue
        s = sharpness(arr)
        if s < min_sharpness:
            dropped.append((p.path, f"too blurry ({s:.1f})"))
            continue
        candidates.append((s, p, img))

    frame = None
    if candidates:
        s, best, img = max(candidates, key=lambda c: c[0])
        data = clean_jpeg(img)
        with Image.open(io.BytesIO(data)) as out:
            w, h = out.size
        frame = Frame(
            jpeg_bytes=data,
            sha256=file_sha256(best.path),
            original_path=best.path,
            sharpness=s,
            width=w,
            height=h,
        )
    return Meal(
        taken_at_utc=photos[0].taken_at_utc,
        source=photos[0].source,
        photos=photos,
        frame=frame,
        dropped=dropped,
    )
