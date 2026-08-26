"""Sensor-health scoring and predictive-maintenance estimates."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .features import SENSORS


def compute_sensor_health(
    raw: pd.DataFrame,
    features: pd.DataFrame,
    anomaly_score: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return hourly health scores and a one-row-per-sensor maintenance summary."""
    health = pd.DataFrame({"timestamp": pd.to_datetime(raw["timestamp"])})
    summaries: list[dict[str, object]] = []
    global_score = np.asarray(anomaly_score, dtype=float) / 100.0

    for sensor in SENSORS:
        missing = raw[sensor].isna().astype(float).to_numpy()
        frozen = np.clip((features[f"{sensor}_unchanged_run"].to_numpy() - 2) / 10, 0, 1)
        residual = np.clip(np.abs(features[f"{sensor}_z_24h"].to_numpy()) / 8.0, 0, 1)
        std6 = features[f"{sensor}_std_6h"].to_numpy(dtype=float)
        baseline_std = max(float(np.quantile(std6, 0.50)), 0.05)
        noisy = np.clip((std6 / baseline_std - 2.0) / 5.0, 0, 1)
        instantaneous_fault = np.maximum.reduce([missing, frozen, 0.72 * residual, 0.65 * noisy, 0.35 * global_score])

        fault_series = pd.Series(instantaneous_fault)
        # Seven-day reliability burden plus a short 24-hour fault memory.
        burden = 0.65 * fault_series.rolling(168, min_periods=1).mean() + 0.35 * fault_series.ewm(span=24, adjust=False).mean()
        sensor_health = np.clip(100.0 * (1.0 - 1.28 * burden.to_numpy()), 0, 100)
        health[f"{sensor}_health"] = sensor_health.round(2)

        # Requirement-specific predictive maintenance: regress the absolute error
        # residual (not timestamps with synthetic labels) over the latest 30 days.
        # A 24-hour median removes diurnal jitter while retaining calibration drift.
        residual_col = f"{sensor}_climatology_residual" if f"{sensor}_climatology_residual" in features else f"{sensor}_residual_24h"
        absolute_residual = np.abs(features[residual_col].to_numpy(dtype=float))
        residual_smooth = pd.Series(absolute_residual).rolling(24, min_periods=6).median().bfill().to_numpy()
        lookback = min(30 * 24, len(sensor_health))
        x_days = np.arange(lookback, dtype=float).reshape(-1, 1) / 24.0
        residual_reg = LinearRegression().fit(x_days, residual_smooth[-lookback:])
        residual_slope_per_day = float(residual_reg.coef_[0])
        current_residual = float(residual_smooth[-1])
        residual_centre = float(np.median(absolute_residual))
        residual_mad = float(np.median(np.abs(absolute_residual - residual_centre)))
        residual_threshold = residual_centre + 4.5 * max(1.4826 * residual_mad, 0.05)

        # Health trend is retained for dashboard context, but maintenance ETA is
        # based on the residual regression above.
        health_reg = LinearRegression().fit(x_days, sensor_health[-lookback:])
        health_slope_per_day = float(health_reg.coef_[0])
        current = float(sensor_health[-1])
        minimum_credible_slope = max(0.01 * residual_threshold, 0.005)
        if current <= 70 or current_residual >= residual_threshold:
            days: float | None = 0.0
            status = "MAINTENANCE DUE"
        elif residual_slope_per_day > minimum_credible_slope:
            days = max(0.0, (residual_threshold - current_residual) / residual_slope_per_day)
            if days > 365:
                days = None
                status = "STABLE (>365 days)"
            else:
                status = "PLAN MAINTENANCE" if days < 30 else "WATCH"
        else:
            days = None
            status = "HEALTHY / NO DEGRADATION"
        summaries.append(
            {
                "sensor": sensor,
                "current_health_score": round(current, 2),
                "health_trend_points_per_day": round(health_slope_per_day, 4),
                "current_abs_error_residual": round(current_residual, 4),
                "residual_trend_units_per_day": round(residual_slope_per_day, 5),
                "residual_maintenance_threshold": round(residual_threshold, 4),
                "days_until_maintenance": None if days is None else round(days, 1),
                "status": status,
            }
        )
    return health, pd.DataFrame(summaries)
