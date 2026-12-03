import io
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from PIL import Image

from glucoast.capture import FolderSource, group_into_meals
from glucoast.capture.folder import photo_time_utc
from glucoast.preprocess import OpenCVPeopleDetector, build_meal, clean_jpeg, load_rgb, sharpness

T0 = datetime(2026, 11, 2, 12, 0, 0)


def test_exif_time_with_offset_becomes_utc(plate_factory):
    p = plate_factory("a.jpg", T0, offset="-05:00")
    t, device, time_from = photo_time_utc(p, "America/New_York")
    assert t == datetime(2026, 11, 2, 17, 0, tzinfo=timezone.utc)
    assert device == "Synthetic Cam" and time_from == "exif"


def test_exif_time_without_offset_uses_default_zone(plate_factory):
    p = plate_factory("a.jpg", datetime(2026, 7, 1, 12, 0), offset=None)
    t, _, _ = photo_time_utc(p, "America/New_York")
    assert t == datetime(2026, 7, 1, 16, 0, tzinfo=timezone.utc)  # EDT in July


def test_photo_without_exif_time_is_marked(plate_factory):
    p = plate_factory("a.jpg", None)
    _, _, time_from = photo_time_utc(p, "America/New_York")
    assert time_from == "file"


def test_iphone_style_heic_rotated(plate_factory, no_people):
    pytest.importorskip("pillow_heif")
    src = plate_factory("src.jpg", datetime(2026, 12, 1, 12, 30), seed=3)
    with Image.open(src) as im:
        exif = im.getexif()
        exif[274] = 6  # orientation: rotate 90, as phones often store it
        heic = src.with_name("IMG_0001.HEIC")
        im.save(heic, format="HEIF", exif=exif.tobytes())
    src.unlink()
    photos = list(FolderSource(heic.parent).photos())
    assert len(photos) == 1 and photos[0].time_from == "exif"
    assert photos[0].taken_at_utc == datetime(2026, 12, 1, 17, 30, tzinfo=timezone.utc)
    meal = build_meal(photos, no_people)
    assert (meal.frame.width, meal.frame.height) == (700, 900)  # rotation applied


def test_grouping_by_gap(plate_factory):
    first = plate_factory("1.jpg", T0, seed=1)
    plate_factory("2.jpg", T0 + timedelta(minutes=2), seed=2)
    plate_factory("3.jpg", T0 + timedelta(hours=3), seed=3)
    photos = list(FolderSource(first.parent).photos())
    groups = group_into_meals(photos, gap_minutes=10)
    assert [len(g) for g in groups] == [2, 1]


def test_sharpest_frame_wins_and_metadata_is_stripped(plate_factory, no_people):
    sharp = plate_factory("sharp.jpg", T0, seed=5)
    blurry = plate_factory("blurry.jpg", T0 + timedelta(minutes=1), seed=5, blur=4)
    photos = list(FolderSource(sharp.parent).photos())
    meal = build_meal(photos, no_people)
    assert meal.frame is not None
    assert meal.frame.original_path == sharp
    assert sharpness(np.asarray(load_rgb(sharp))) > sharpness(np.asarray(load_rgb(blurry)))
    with Image.open(io.BytesIO(meal.frame.jpeg_bytes)) as out:
        assert len(out.getexif()) == 0
        assert "exif" not in out.info and "icc_profile" not in out.info
        assert max(out.size) <= 1568


def test_frames_with_people_are_dropped(plate_factory):
    class AlwaysPeople:
        def has_people(self, rgb):
            return True

    p = plate_factory("a.jpg", T0)
    meal = build_meal(list(FolderSource(p.parent).photos()), AlwaysPeople())
    assert meal.frame is None
    assert meal.dropped[0][1] == "person or face detected"


def test_very_blurry_only_photo_is_dropped(plate_factory, no_people):
    p = plate_factory("a.jpg", T0, blur=25)
    meal = build_meal(list(FolderSource(p.parent).photos()), no_people)
    assert meal.frame is None
    assert "blurry" in meal.dropped[0][1]


def test_opencv_detector_passes_plain_plates(plate_factory):
    det = OpenCVPeopleDetector()
    for seed in range(8):
        p = plate_factory(f"{seed}.jpg", T0, seed=seed)
        assert det.has_people(np.asarray(load_rgb(p))) is False


def test_clean_jpeg_resizes():
    img = Image.new("RGB", (4000, 3000), (10, 20, 30))
    with Image.open(io.BytesIO(clean_jpeg(img))) as out:
        assert out.size == (1568, 1176)
