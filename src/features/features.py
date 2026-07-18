import numpy as np
import pandas as pd


def add_simple_rate_features(df: pd.DataFrame, duration_col: str = "Flow Duration") -> pd.DataFrame:
    df = df.copy()
    if duration_col in df.columns and pd.api.types.is_numeric_dtype(df[duration_col]):
        seconds = df[duration_col] / 1e6
        seconds = seconds.replace({0: 1e-6})
        for num_col in [
            "Total Fwd Packets",
            "Total Backward Packets",
            "Total Length of Fwd Packets",
            "Total Length of Bwd Packets",
        ]:
            if num_col in df.columns:
                rate_col = num_col + "_per_sec"
                rate = df[num_col] / seconds
                # Replace inf / -inf with NaN; they will be dropped later
                rate = rate.replace([np.inf, -np.inf], np.nan)
                df[rate_col] = rate
    return df
