"""The repo is public: make sure personal data and keys can't be committed."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SENSITIVE = [
    ".env",
    ".env.local",
    "data/glucoast.sqlite",
    "data/frames/abc.jpg",
    "photos/IMG_0001.HEIC",
    "meal.jpg",
    "grid_5min.parquet",
    "clarity_export.csv",
    "pump_history.xlsx",
    "tconnect.json",
    "api_secret.txt",
    "client.pem",
]

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout"
)


@pytest.mark.parametrize("path", SENSITIVE)
def test_sensitive_paths_are_ignored(path):
    r = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT)
    assert r.returncode == 0, f"{path} would not be ignored"


def test_env_example_is_not_ignored():
    r = subprocess.run(["git", "check-ignore", "-q", "--no-index", ".env.example"], cwd=ROOT)
    assert r.returncode == 1


def test_no_tracked_file_looks_like_data():
    out = subprocess.run(
        ["git", "ls-files", "-ci", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    assert out == "", f"tracked files match ignore rules: {out}"
