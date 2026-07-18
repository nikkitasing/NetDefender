from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier


@dataclass
class BaselineResult:
    model_name: str
    classification_report: Dict[str, Dict[str, float]]
    confusion_matrix: np.ndarray


def train_logistic_regression(X_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    clf = LogisticRegression(max_iter=1000, n_jobs=-1)
    clf.fit(X_train, y_train)
    return clf


def train_decision_tree(X_train: np.ndarray, y_train: np.ndarray) -> DecisionTreeClassifier:
    clf = DecisionTreeClassifier(max_depth=None, random_state=42)
    clf.fit(X_train, y_train)
    return clf


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray) -> BaselineResult:
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    return BaselineResult(model_name=type(model).__name__, classification_report=report, confusion_matrix=cm)


def prepare_X_y(df: pd.DataFrame, target_col: str) -> Tuple[np.ndarray, np.ndarray]:
    # Use only numeric feature columns to avoid string-to-float issues
    feature_cols = [
        c
        for c in df.columns
        if c != target_col and pd.api.types.is_numeric_dtype(df[c])
    ]
    X = df[feature_cols].values
    y = df[target_col].values
    return X, y
