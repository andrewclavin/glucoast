"""Settings from the environment (and a gitignored .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _float_or_none(name: str) -> float | None:
    v = os.environ.get(name, "").strip()
    return float(v) if v else None


@dataclass
class Settings:
    data_dir: Path
    grid_path: Path | None
    photo_tz: str
    person_id: str

    @property
    def db_path(self) -> Path:
        return self.data_dir / "glucoast.sqlite"

    @property
    def frames_dir(self) -> Path:
        return self.data_dir / "frames"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"


def load_settings(env_file: str | os.PathLike | None = None) -> Settings:
    load_dotenv(env_file or ".env", override=False)
    grid = os.environ.get("GLUCOAST_GRID_PATH", "").strip()
    return Settings(
        data_dir=Path(os.environ.get("GLUCOAST_DATA_DIR", "./data")).expanduser(),
        grid_path=Path(grid).expanduser() if grid else None,
        photo_tz=os.environ.get("GLUCOAST_PHOTO_TZ", "America/New_York"),
        person_id=os.environ.get("GLUCOAST_PERSON_ID", "p1"),
    )


def price_per_mtok(prefix: str) -> tuple[float | None, float | None]:
    """(input, output) USD per million tokens from GLUCOAST_PRICE_<PREFIX>_IN/OUT."""
    return (
        _float_or_none(f"GLUCOAST_PRICE_{prefix}_IN"),
        _float_or_none(f"GLUCOAST_PRICE_{prefix}_OUT"),
    )


def cost_usd(prefix: str, input_tokens: int | None, output_tokens: int | None) -> float | None:
    p_in, p_out = price_per_mtok(prefix)
    if p_in is None or p_out is None or input_tokens is None or output_tokens is None:
        return None
    return round((input_tokens * p_in + output_tokens * p_out) / 1_000_000, 6)
