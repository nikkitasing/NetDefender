from pathlib import Path

import joblib
import pandas as pd

from src.data.preprocess import train_val_test_split, scale_numeric_features
from src.models.baselines import evaluate_model, prepare_X_y, train_decision_tree, train_logistic_regression
from src.models.rf_xgb import evaluate_advanced_model, train_random_forest, train_xgboost
from src.utils.config import OUTPUTS_DIR
from src.utils.logging_utils import get_logger


logger = get_logger(__name__)


def main() -> None:
    data_path = Path("data_processed/cicids2017_basic.parquet")
    df = pd.read_parquet(data_path)
    target_col = "binary_label"

    train_df, val_df, test_df = train_val_test_split(df, target_col=target_col)
    train_df, val_df, test_df, scaler = scale_numeric_features(train_df, val_df, test_df, target_col)

    X_train, y_train = prepare_X_y(train_df, target_col)
    X_val, y_val = prepare_X_y(val_df, target_col)
    X_test, y_test = prepare_X_y(test_df, target_col)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    models_dir = OUTPUTS_DIR / "models"
    models_dir.mkdir(exist_ok=True)

    # Baselines
    logreg = train_logistic_regression(X_train, y_train)
    dt = train_decision_tree(X_train, y_train)

    for model in [logreg, dt]:
        res = evaluate_model(model, X_test, y_test)
        logger.info("%s F1 (binary): %.4f", res.model_name, res.classification_report["1"]["f1-score"])

    # Advanced models
    rf = train_random_forest(X_train, y_train)
    xgb = train_xgboost(X_train, y_train)

    for model in [rf, xgb]:
        res = evaluate_advanced_model(model, X_test, y_test)
        logger.info("%s F1 (binary): %.4f", res.model_name, res.classification_report["1"]["f1-score"])

    # Save one main model + scaler for simulator
    joblib.dump(rf, models_dir / "rf_baseline.joblib")
    joblib.dump(scaler, models_dir / "scaler.joblib")
    logger.info("Saved RF baseline and scaler under %s", models_dir)


if __name__ == "__main__":
    main()
