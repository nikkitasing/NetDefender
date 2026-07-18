import time
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from src.utils.config import DATA_PROCESSED_DIR


def replay(
    api_url: str = "http://localhost:8000/predict",
    source: Optional[Path] = None,
    rate_hz: float = 10.0,
    limit: Optional[int] = 100,
) -> None:
    source = source or (DATA_PROCESSED_DIR / "cicids2017_basic.parquet")
    df = pd.read_parquet(source)
    interval = 1.0 / rate_hz
    for i, (_, row) in enumerate(df.iterrows()):
        if limit is not None and i >= limit:
            break
        payload = row.to_dict()
        _ = requests.post(api_url, json=payload, timeout=5)
        time.sleep(interval)


if __name__ == "__main__":
    replay()
