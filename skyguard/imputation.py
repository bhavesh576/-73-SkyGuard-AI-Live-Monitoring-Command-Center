"""Anomaly-aware interpolation plus a constant-velocity Kalman smoother."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import SENSORS


def _kalman_pass(observations: np.ndarray, valid: np.ndarray, reverse: bool = False) -> np.ndarray:
    obs = observations[::-1].copy() if reverse else observations.copy()
    mask = valid[::-1].copy() if reverse else valid.copy()
    n = len(obs)
    result = np.empty(n, dtype=float)
    finite = obs[np.isfinite(obs) & mask]
    initial = float(finite[0]) if len(finite) else 0.0
    state = np.array([initial, 0.0])  # value, hourly velocity
    covariance = np.eye(2) * 10.0
    transition = np.array([[1.0, 1.0], [0.0, 1.0]])
    observation = np.array([[1.0, 0.0]])
    process_noise = np.array([[0.04, 0.0], [0.0, 0.01]])
    measurement_noise = np.array([[0.35]])

    for i in range(n):
        state = transition @ state
        covariance = transition @ covariance @ transition.T + process_noise
        if mask[i] and np.isfinite(obs[i]):
            innovation = obs[i] - float((observation @ state)[0])
            s = float((observation @ covariance @ observation.T + measurement_noise)[0, 0])
            gain = (covariance @ observation.T)[:, 0] / s
            state = state + gain * innovation
            covariance = (np.eye(2) - np.outer(gain, observation[0])) @ covariance
        result[i] = state[0]
    return result[::-1] if reverse else result


def _kalman_smooth(values: pd.Series, replace_mask: np.ndarray) -> np.ndarray:
    arr = values.to_numpy(dtype=float)
    valid = np.isfinite(arr) & ~replace_mask
    forward = _kalman_pass(arr, valid, reverse=False)
    backward = _kalman_pass(arr, valid, reverse=True)
    smooth = 0.5 * (forward + backward)
    # Linear interpolation is robust over long drifts/dropouts; blend it with Kalman.
    interp = pd.Series(np.where(valid, arr, np.nan)).interpolate(limit_direction="both").to_numpy()
    estimate = 0.65 * smooth + 0.35 * interp
    out = arr.copy()
    out[replace_mask | ~np.isfinite(arr)] = estimate[replace_mask | ~np.isfinite(arr)]
    return out


def impute_detected_anomalies(
    raw: pd.DataFrame,
    features: pd.DataFrame,
    detected: np.ndarray,
    root_causes: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Replace only implicated sensor readings; preserve trustworthy observations."""
    detected = np.asarray(detected, dtype=bool)
    causes = np.asarray(root_causes, dtype=object)
    output = pd.DataFrame({"timestamp": pd.to_datetime(raw["timestamp"])})
    masks: dict[str, np.ndarray] = {}

    z_matrix = np.column_stack([np.abs(features[f"{s}_z_24h"].to_numpy()) for s in SENSORS])
    dominant = np.argmax(z_matrix, axis=1)
    for sensor_idx, sensor in enumerate(SENSORS):
        missing = raw[sensor].isna().to_numpy()
        frozen = features[f"{sensor}_unchanged_run"].to_numpy() >= 3
        extreme = np.abs(features[f"{sensor}_z_24h"].to_numpy()) >= 3.5
        sensor_mask = missing.copy()
        sensor_mask |= detected & frozen
        sensor_mask |= detected & extreme
        sensor_mask |= detected & np.isin(causes, ["NOISE", "PHYSICS_VIOLATION"]) 
        sensor_mask |= detected & (causes == "DRIFT") & (dominant == sensor_idx)
        if sensor == "temperature":
            sensor_mask |= detected & (causes == "SPIKE")
        masks[sensor] = sensor_mask
        output[f"raw_{sensor}"] = raw[sensor]
        output[f"imputed_{sensor}"] = _kalman_smooth(raw[sensor], sensor_mask)
        output[f"{sensor}_was_imputed"] = sensor_mask.astype("int8")
    return output, masks
