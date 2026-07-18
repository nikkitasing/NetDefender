from pathlib import Path
from typing import List

import pandas as pd

from src.utils.config import DATA_RAW_DIR
from src.utils.logging_utils import get_logger


logger = get_logger(__name__)


def find_raw_csv_files(root: Path | None = None) -> List[Path]:
    base = root or DATA_RAW_DIR
    if not base.exists():
        logger.warning("DATA_RAW_DIR does not exist: %s", base)
        return []
    return sorted(base.glob("**/*.csv"))


def load_raw_flows(csv_paths: List[Path]) -> pd.DataFrame:
    if not csv_paths:
        raise FileNotFoundError("No CSV files provided to load_raw_flows.")
    frames = []
    for p in csv_paths:
        logger.info("Loading raw CSV: %s", p)
        frames.append(pd.read_csv(p))
    df = pd.concat(frames, ignore_index=True)
    logger.info("Loaded %d rows from %d files", len(df), len(frames))
    return df
