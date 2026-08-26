"""SHAP TreeExplainer integration and operator-friendly anomaly narratives."""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
import shap

from .features import SENSORS
from .root_cause import RootCauseClassifier


def _friendly_feature(name: str) -> str:
    text = name.replace("_", " ")
    text = re.sub(r"(\d+)h", r"\1-hour", text)
    return text


def _selected_class_shap(values: object, predicted: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Normalize old/new SHAP multiclass return conventions to (rows, features)."""
    class_to_idx = {str(c): i for i, c in enumerate(classes)}
    if isinstance(values, list):
        return np.vstack([np.asarray(values[class_to_idx[str(label)]])[i] for i, label in enumerate(predicted)])
    arr = np.asarray(values)
    if arr.ndim == 3:
        # SHAP >=0.45: rows x features x outputs.
        return np.vstack([arr[i, :, class_to_idx[str(label)]] for i, label in enumerate(predicted)])
    if arr.ndim == 2:
        return arr
    raise ValueError(f"Unsupported SHAP output shape: {arr.shape}")


def build_shap_explanations(
    classifier: RootCauseClassifier,
    x: pd.DataFrame,
    raw: pd.DataFrame,
    predicted: np.ndarray,
    confidence: np.ndarray,
) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """Explain each passed anomaly and return narratives plus SHAP feature values."""
    if len(x) == 0:
        return [], pd.DataFrame(index=x.index), pd.DataFrame(columns=["feature", "mean_abs_shap"])
    aligned = x[classifier.feature_names]
    explainer = shap.TreeExplainer(classifier.model)
    values = explainer.shap_values(aligned, check_additivity=False)
    selected = _selected_class_shap(values, predicted, classifier.model.classes_)
    shap_frame = pd.DataFrame(selected, index=x.index, columns=classifier.feature_names)
    top_idx = np.argmax(np.abs(selected), axis=1)
    top_features = [classifier.feature_names[i] for i in top_idx]
    narratives: list[str] = []

    for pos, (idx, cause) in enumerate(zip(x.index, predicted, strict=True)):
        row = x.loc[idx]
        raw_row = raw.loc[idx]
        top = _friendly_feature(top_features[pos])
        conf = 100.0 * float(confidence[pos])
        if cause == "COMM_ERROR":
            missing = [s for s in SENSORS if pd.isna(raw_row[s])]
            detail = f"no telemetry was received for {', '.join(missing) if missing else 'the AWS packet'}"
        elif cause == "FROZEN_SENSOR":
            runs = {s: float(row.get(f"{s}_unchanged_run", 0)) for s in SENSORS}
            sensor = max(runs, key=runs.get)
            detail = f"{sensor} repeated an identical value for {int(runs[sensor]) + 1} consecutive hours"
        elif cause == "SPIKE":
            zvals = {s: abs(float(row.get(f"{s}_z_24h", 0))) for s in SENSORS}
            sensor = max(zvals, key=zvals.get)
            value = float(row[sensor])
            unit = {"temperature": "°C", "pressure": " hPa", "humidity": "%"}[sensor]
            detail = f"{sensor} {value:.1f}{unit} is {zvals[sensor]:.1f} robust standard deviations from its 24-hour rolling median"
        elif cause == "DRIFT":
            slopes = {s: float(row.get(f"{s}_slope_168h", 0)) * 24 for s in SENSORS}
            sensor = max(slopes, key=lambda key: abs(slopes[key]))
            detail = f"{sensor} has a sustained calibration trend of {slopes[sensor]:+.2f} units/day against its 7-day baseline"
        elif cause == "PHYSICS_VIOLATION":
            detail = (
                f"temperature is {float(row['temperature']):.1f}°C with {float(row['humidity']):.1f}% humidity "
                f"(dew point {float(row['dew_point']):.1f}°C) while pressure changed "
                f"{float(row['pressure_delta_1h']):+.1f} hPa/hour"
            )
        else:  # NOISE
            stds = {s: float(row.get(f"{s}_std_6h", 0)) for s in SENSORS}
            sensor = max(stds, key=stds.get)
            detail = f"a high-variance burst raised the 6-hour {sensor} standard deviation to {stds[sensor]:.2f}"
        narratives.append(
            f"Anomaly detected: {detail}. Root cause: {cause} ({conf:.1f}% confidence); "
            f"SHAP's strongest decision driver was {top}."
        )

    importance = (
        shap_frame.abs().mean(axis=0).sort_values(ascending=False).rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"})
    )
    return narratives, shap_frame, importance
