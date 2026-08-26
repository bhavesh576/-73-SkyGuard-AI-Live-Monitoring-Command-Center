"""Causal feature engineering for three AWS inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

SENSORS = ["temperature", "pressure", "humidity"]


def dew_point_celsius(temperature: pd.Series, humidity: pd.Series) -> pd.Series:
    """Magnus approximation, valid for ordinary near-surface AWS conditions."""
    rh = humidity.clip(0.1, 100.0)
    a, b = 17.625, 243.04
    gamma = np.log(rh / 100.0) + (a * temperature) / (b + temperature)
    return (b * gamma) / (a - gamma)


def causal_fill(df: pd.DataFrame) -> pd.DataFrame:
    """Fill for model features without changing raw missingness indicators."""
    filled = df[SENSORS].copy()
    # Limited interpolation handles brief comms gaps; seasonal/hour medians are fallback.
    filled = filled.interpolate(method="linear", limit=24, limit_direction="both")
    hours = pd.to_datetime(df["timestamp"]).dt.hour
    for col in SENSORS:
        hour_median = filled.groupby(hours)[col].transform("median")
        filled[col] = filled[col].fillna(hour_median).fillna(filled[col].median())
    return filled


def _unchanged_run(series: pd.Series, tolerance: float) -> pd.Series:
    same = series.diff().abs().le(tolerance) & series.notna() & series.shift(1).notna()
    groups = (~same).cumsum()
    run = same.groupby(groups).cumsum()
    return run.astype(float)


def _rolling_slope(series: pd.Series, window: int) -> pd.Series:
    # A fast least-squares slope over equally spaced samples.
    x = np.arange(window, dtype=float)
    x -= x.mean()
    denom = float(np.dot(x, x))
    return series.rolling(window, min_periods=max(4, window // 2)).apply(
        lambda y: float(np.dot(x[-len(y) :] - x[-len(y) :].mean(), y - np.mean(y)) / np.dot(x[-len(y) :] - x[-len(y) :].mean(), x[-len(y) :] - x[-len(y) :].mean()))
        if len(y) > 2 and np.nanstd(y) > 1e-12
        else 0.0,
        raw=True,
    )


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create rolling, derivative, physical, correlation and cyclical features.

    Rolling statistics use only current/past rows, avoiding look-ahead leakage during
    live operation. Raw model inputs remain exactly temperature, pressure and humidity.
    """
    ts = pd.to_datetime(df["timestamp"])
    raw = df[SENSORS]
    clean = causal_fill(df)
    f = pd.DataFrame(index=df.index)

    for col in SENSORS:
        f[col] = clean[col]
        f[f"{col}_missing"] = raw[col].isna().astype(float)
        f[f"{col}_delta_1h"] = clean[col].diff().fillna(0.0)
        tolerance = {"temperature": 0.005, "pressure": 0.005, "humidity": 0.005}[col]
        f[f"{col}_unchanged_run"] = _unchanged_run(raw[col], tolerance)
        for window in (3, 6, 24):
            shifted = clean[col].shift(1)
            roll = shifted.rolling(window, min_periods=max(2, window // 3))
            median = roll.median()
            f[f"{col}_mean_{window}h"] = roll.mean()
            f[f"{col}_std_{window}h"] = roll.std(ddof=0)
            f[f"{col}_median_{window}h"] = median
            f[f"{col}_mad_{window}h"] = (shifted - median).abs().rolling(window, min_periods=max(2, window // 3)).median()
        f[f"{col}_slope_24h"] = _rolling_slope(clean[col].shift(1).bfill(), 24)
        f[f"{col}_slope_168h"] = _rolling_slope(clean[col].shift(1).bfill(), 168)
        f[f"{col}_residual_24h"] = clean[col] - f[f"{col}_median_24h"]
        f[f"{col}_z_24h"] = f[f"{col}_residual_24h"] / (f[f"{col}_mad_24h"] * 1.4826 + 0.15)

    f["dew_point"] = dew_point_celsius(clean["temperature"], clean["humidity"])
    f["dew_point_depression"] = clean["temperature"] - f["dew_point"]
    f["heat_humidity_interaction"] = clean["temperature"] * clean["humidity"] / 100.0

    # Correlation drift: short-term coupling versus a seasonal 7-day baseline.
    corr_th_24 = clean["temperature"].rolling(24, min_periods=12).corr(clean["humidity"])
    corr_tp_24 = clean["temperature"].rolling(24, min_periods=12).corr(clean["pressure"])
    corr_th_168 = clean["temperature"].rolling(168, min_periods=48).corr(clean["humidity"])
    corr_tp_168 = clean["temperature"].rolling(168, min_periods=48).corr(clean["pressure"])
    f["corr_temp_humidity_24h"] = corr_th_24
    f["corr_temp_pressure_24h"] = corr_tp_24
    f["corr_drift_temp_humidity"] = (corr_th_24 - corr_th_168).abs()
    f["corr_drift_temp_pressure"] = (corr_tp_24 - corr_tp_168).abs()

    hour = ts.dt.hour + ts.dt.minute / 60.0
    day = ts.dt.dayofyear
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    f["hour2_sin"] = np.sin(4 * np.pi * hour / 24)
    f["hour2_cos"] = np.cos(4 * np.pi * hour / 24)
    f["season_sin"] = np.sin(2 * np.pi * day / 365.25)
    f["season_cos"] = np.cos(2 * np.pi * day / 365.25)
    f["season2_sin"] = np.sin(4 * np.pi * day / 365.25)
    f["season2_cos"] = np.cos(4 * np.pi * day / 365.25)
    f["is_monsoon"] = ts.dt.month.between(6, 9).astype(float)
    f["is_winter"] = ((ts.dt.month == 12) | (ts.dt.month <= 2)).astype(float)
    f["missing_count"] = raw.isna().sum(axis=1).astype(float)

    # Early rolling windows and constant-window correlations are made finite.
    f = f.replace([np.inf, -np.inf], np.nan)
    for col in f.columns:
        f[col] = f[col].fillna(f[col].median())
    return f.astype("float32")


class ClimatologyResidualizer:
    """Harmonic weather baseline fitted on clean history, not anomaly labels at test.

    A periodic regression generalizes from the first half-year to unseen seasons and
    prevents ordinary monsoon/winter transitions being mistaken for sensor faults.
    Sustained calibration bias remains visible because residuals are against this
    fixed baseline rather than an adapting rolling median.
    """

    basis_columns = [
        "hour_sin", "hour_cos", "hour2_sin", "hour2_cos",
        "season_sin", "season_cos", "season2_sin", "season2_cos",
        "is_monsoon", "is_winter",
    ]
    # Pressure has no monsoon step in the barometric climatology; fitting one from a
    # partial year causes poor extrapolation after September. Sensor-specific bases
    # encode this physical distinction while retaining train-only coefficients.
    sensor_basis = {
        "temperature": basis_columns,
        "humidity": basis_columns,
        "pressure": ["hour2_sin", "hour2_cos", "season_sin", "season_cos"],
    }

    def __init__(self) -> None:
        self.models: dict[str, Ridge] = {}
        self.centres: dict[str, float] = {}
        self.scales: dict[str, float] = {}

    def fit(self, features: pd.DataFrame, normal_mask: np.ndarray) -> "ClimatologyResidualizer":
        for sensor in SENSORS:
            columns = self.sensor_basis[sensor]
            x = features.loc[normal_mask, columns].to_numpy(dtype=float)
            model = Ridge(alpha=0.35)
            y = features.loc[normal_mask, sensor].to_numpy(dtype=float)
            model.fit(x, y)
            train_residual = y - model.predict(x)
            centre = float(np.median(train_residual))
            mad = float(np.median(np.abs(train_residual - centre)))
            self.models[sensor] = model
            self.centres[sensor] = centre
            self.scales[sensor] = max(1.4826 * mad, 0.15)
        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        out = features.copy()
        for sensor in SENSORS:
            x = out[self.sensor_basis[sensor]].to_numpy(dtype=float)
            expected = self.models[sensor].predict(x)
            residual = out[sensor].to_numpy(dtype=float) - expected
            out[f"{sensor}_climatology_expected"] = expected.astype(np.float32)
            out[f"{sensor}_climatology_residual"] = residual.astype(np.float32)
            out[f"{sensor}_climatology_z"] = ((residual - self.centres[sensor]) / self.scales[sensor]).astype(np.float32)
        return out

    def fit_transform(self, features: pd.DataFrame, normal_mask: np.ndarray) -> pd.DataFrame:
        return self.fit(features, normal_mask).transform(features)


def model_feature_columns(features: pd.DataFrame) -> list[str]:
    """Return the stable feature contract used by model layers."""
    return list(features.columns)
