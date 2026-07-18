from dataclasses import dataclass
from typing import Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from xgboost import XGBClassifier


@dataclass
class AdvancedModelResult:
    model_name: str
    classification_report: Dict[str, Dict[str, float]]


def train_random_forest(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced_subsample",
    )
    clf.fit(X_train, y_train)
    return clf


def train_xgboost(X_train: np.ndarray, y_train: np.ndarray) -> XGBClassifier:
    clf = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(X_train, y_train)
    return clf


def evaluate_advanced_model(model, X_test: np.ndarray, y_test: np.ndarray) -> AdvancedModelResult:
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    return AdvancedModelResult(model_name=type(model).__name__, classification_report=report)
