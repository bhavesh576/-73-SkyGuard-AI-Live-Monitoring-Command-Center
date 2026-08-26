"""Supervised fault-type classification and SHAP-backed explanations."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import copy
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

FAULT_CLASSES = ["SPIKE", "FROZEN_SENSOR", "DRIFT", "COMM_ERROR", "PHYSICS_VIOLATION", "NOISE"]


@dataclass
class RootCauseEvaluation:
    accuracy: float
    macro_f1: float
    classification_report: dict
    confusion_matrix: list[list[int]]
    labels: list[str]
    train_rows: int
    test_rows: int


class RootCauseClassifier:
    """Random Forest classifier over engineered and detector-layer features."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.model = RandomForestClassifier(
            n_estimators=240,
            max_depth=16,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            max_features="sqrt",
            random_state=seed,
            n_jobs=-1,
        )

    def fit_evaluate(self, x: pd.DataFrame, labels: pd.Series) -> RootCauseEvaluation:
        mask = labels.isin(FAULT_CLASSES)
        x_anom = x.loc[mask].copy()
        y = labels.loc[mask].astype(str)
        self.feature_names = list(x_anom.columns)
        x_train, x_test, y_train, y_test = train_test_split(
            x_anom,
            y,
            test_size=0.27,
            random_state=self.seed,
            stratify=y,
        )
        evaluation_model = copy.deepcopy(self.model)
        evaluation_model.fit(x_train, y_train)
        pred = evaluation_model.predict(x_test)
        evaluation = RootCauseEvaluation(
            accuracy=float(accuracy_score(y_test, pred)),
            macro_f1=float(f1_score(y_test, pred, average="macro")),
            classification_report=classification_report(y_test, pred, labels=FAULT_CLASSES, output_dict=True, zero_division=0),
            confusion_matrix=confusion_matrix(y_test, pred, labels=FAULT_CLASSES).tolist(),
            labels=FAULT_CLASSES,
            train_rows=len(x_train),
            test_rows=len(x_test),
        )
        # Refit all labelled synthetic faults for the deployed root-cause model.
        self.model.fit(x_anom, y)
        return evaluation

    def predict(self, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        aligned = x[self.feature_names]
        labels = self.model.predict(aligned)
        probabilities = self.model.predict_proba(aligned)
        confidence = probabilities.max(axis=1)
        return labels, confidence

    def save(self, path: Path) -> None:
        joblib.dump(self, path, compress=3)
