from __future__ import annotations
from pathlib import Path
import pandas as pd
from pharmapulse.config import PATHS

RAW_FILES = ["drugsComTrain_raw.csv", "drugsComTest_raw.csv"]

def build_bronze(raw_dir: Path | None = None) -> Path:
    raw_dir = raw_dir or PATHS.data_raw
    PATHS.data_bronze.mkdir(parents=True, exist_ok=True)

    frames = []
    for f in RAW_FILES:
        p = raw_dir / f
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {p}. Download dataset CSVs and place them in data/raw/."
            )
        frames.append(pd.read_csv(p))

    df = pd.concat(frames, ignore_index=True)
    out = PATHS.data_bronze / "reviews.parquet"
    df.to_parquet(out, index=False)
    return out
