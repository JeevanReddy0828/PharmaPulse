from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Paths:
    root: Path = Path(__file__).resolve().parents[1]
    data_raw: Path = root / "data" / "raw"
    data_bronze: Path = root / "data" / "bronze"
    data_silver: Path = root / "data" / "silver"
    data_gold: Path = root / "data" / "gold"
    artifacts: Path = root / "artifacts"
    reports: Path = root / "reports"

PATHS = Paths()
