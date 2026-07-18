from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI

from src.utils.config import OUTPUTS_DIR


MODEL_PATH = OUTPUTS_DIR / "models" / "rf_baseline.joblib"
SCALER_PATH = OUTPUTS_DIR / "models" / "scaler.joblib"

app = FastAPI(title="NetDefender Inference API")


def _load_artifact(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Artifact not found: {path}")
    return joblib.load(path)


@app.on_event("startup")
def load_model() -> None:
    app.state.model = _load_artifact(MODEL_PATH)
    app.state.scaler = _load_artifact(SCALER_PATH)


@app.post("/predict")
def predict(flow: Dict[str, Any]) -> Dict[str, Any]:
    df = pd.DataFrame([flow])
    scaler = app.state.scaler
    model = app.state.model

    # Identify numeric columns and drop label if present
    numeric_cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
    if "binary_label" in numeric_cols:
        numeric_cols.remove("binary_label")

    df_scaled = df.copy()
    if numeric_cols:
        df_scaled[numeric_cols] = scaler.transform(df[numeric_cols])

    proba = model.predict_proba(df_scaled[numeric_cols])
    pred = model.predict(df_scaled[numeric_cols])
    return {"prediction": int(pred[0]), "probabilities": proba[0].tolist()}
