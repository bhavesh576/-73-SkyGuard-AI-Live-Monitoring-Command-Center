"""Physics, statistical and classical-ML layers of the hybrid ensemble."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM

from .config import SkyGuardConfig
from .features import SENSORS


def _linear_tail_score(values: np.ndarray, reference: np.ndarray, low_q: float = 0.94, high_q: float = 0.999) -> np.ndarray:
    """Map anomaly strength to [0,1] using normal-training tail quantiles."""
    lo, hi = np.quantile(reference, [low_q, high_q])
    if hi <= lo + 1e-9:
        hi = lo + max(float(np.std(reference)), 1e-3)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


@dataclass
class PhysicsRuleDetector:
    config: SkyGuardConfig

    def score(self, raw: pd.DataFrame, features: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        n = len(raw)
        candidates: list[tuple[np.ndarray, str]] = []

        missing = raw[SENSORS].isna().any(axis=1).to_numpy()
        candidates.append((missing.astype(float), "telemetry missing"))

        t = features["temperature"].to_numpy()
        p = features["pressure"].to_numpy()
        h = features["humidity"].to_numpy()
        dp = features["dew_point"].to_numpy()
        dt = np.abs(features["temperature_delta_1h"].to_numpy())
        dpr = features["pressure_delta_1h"].to_numpy()
        dh = np.abs(features["humidity_delta_1h"].to_numpy())

        candidates.extend(
            [
                (((t < -15) | (t > 50)).astype(float), "temperature outside physical range"),
                (((h < 0) | (h > 100)).astype(float), "relative humidity outside 0-100%"),
                ((np.abs(p - self.config.expected_station_pressure_hpa) > 25).astype(float), "pressure inconsistent with station altitude"),
                (np.clip((dt - 4.0) / 2.0, 0, 1) * (np.abs(features["temperature_residual_24h"].to_numpy()) > 3.0), "temperature rate exceeds 5 C/hour"),
                (np.clip((np.abs(dpr) - 3.0) / 3.0, 0, 1) * (np.abs(features["pressure_residual_24h"].to_numpy()) > 2.0), "pressure changes implausibly fast"),
                (np.clip((dh - 18.0) / 18.0, 0, 1) * (np.abs(features["humidity_residual_24h"].to_numpy()) > 12.0), "humidity changes implausibly fast"),
                (((dp > t + 0.25) | ((t > 38) & (h > 90) & (dp > 32))).astype(float), "dew-point/heat-humidity physics violation"),
                (((t > 38) & (h > 90) & (dpr < -1.0)).astype(float), "hot-saturated air with falling pressure"),
            ]
        )

        for sensor in SENSORS:
            run = features[f"{sensor}_unchanged_run"].to_numpy()
            candidates.append((np.clip((run - 1.0) / 3.0, 0, 1), f"{sensor} sensor is frozen"))

        stack = np.vstack([x[0] for x in candidates])
        # Dominant rule plus corroborating rule: bounded and interpretable.
        sorted_scores = np.sort(stack, axis=0)
        score = np.clip(sorted_scores[-1] + 0.15 * sorted_scores[-2], 0, 1)
        winner = np.argmax(stack, axis=0)
        reasons = [candidates[int(i)][1] if score[j] > 0 else "no physics rule fired" for j, i in enumerate(winner)]
        return score.astype("float32"), reasons


class StatisticalDetector:
    """Ensemble of global Z-score, Tukey IQR and rolling-MAD tests."""

    def fit(self, features: pd.DataFrame, normal_mask: np.ndarray) -> "StatisticalDetector":
        train = features.loc[normal_mask]
        self.params: dict[str, dict[str, float]] = {}
        for sensor in SENSORS:
            x = train[sensor].to_numpy(dtype=float)
            q1, q3 = np.quantile(x, [0.25, 0.75])
            self.params[sensor] = {
                "mean": float(np.mean(x)),
                "std": float(np.std(x) + 1e-6),
                "q1": float(q1),
                "q3": float(q3),
                "iqr": float(q3 - q1 + 1e-6),
                "local_z_q95": float(np.quantile(np.abs(train[f"{sensor}_z_24h"]), 0.95)),
                "local_z_q999": float(np.quantile(np.abs(train[f"{sensor}_z_24h"]), 0.999)),
                "std6_q95": float(np.quantile(train[f"{sensor}_std_6h"], 0.95)),
                "std6_q999": float(np.quantile(train[f"{sensor}_std_6h"], 0.999)),
                "climate_q95": float(np.quantile(np.abs(train[f"{sensor}_climatology_z"]), 0.95)),
                "climate_q999": float(np.quantile(np.abs(train[f"{sensor}_climatology_z"]), 0.999)),
            }
        return self

    @staticmethod
    def _range_score(x: np.ndarray, lo: float, hi: float, scale: float) -> np.ndarray:
        outside = np.maximum(lo - x, x - hi)
        return np.clip(outside / max(scale, 1e-6), 0, 1)

    def score(self, features: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        components: dict[str, np.ndarray] = {}
        sensor_scores = []
        for sensor in SENSORS:
            prm = self.params[sensor]
            x = features[sensor].to_numpy(dtype=float)
            z = np.abs((x - prm["mean"]) / prm["std"])
            z_score = np.clip((z - 3.0) / 3.0, 0, 1)

            # Tukey outer fence (3 IQR) avoids flagging normal Pune seasons.
            lo, hi = prm["q1"] - 3.0 * prm["iqr"], prm["q3"] + 3.0 * prm["iqr"]
            iqr_score = self._range_score(x, lo, hi, 1.5 * prm["iqr"])

            local_z = np.abs(features[f"{sensor}_z_24h"].to_numpy(dtype=float))
            mad_score = np.clip(
                (local_z - prm["local_z_q95"]) / max(prm["local_z_q999"] - prm["local_z_q95"], 0.25), 0, 1
            )
            std6 = features[f"{sensor}_std_6h"].to_numpy(dtype=float)
            variance_score = np.clip(
                (std6 - prm["std6_q95"]) / max(prm["std6_q999"] - prm["std6_q95"], 0.1), 0, 1
            )
            climate_z = np.abs(features[f"{sensor}_climatology_z"].to_numpy(dtype=float))
            climate_score = np.clip(
                (climate_z - prm["climate_q95"]) / max(prm["climate_q999"] - prm["climate_q95"], 0.35), 0, 1
            )
            # Rolling windows remain elevated for hours after a repaired spike. Gate
            # contextual evidence by a current-sample signal to avoid alarm tails.
            current_gate = np.maximum.reduce([z_score, iqr_score, climate_score])
            mad_score = mad_score * (0.08 + 0.92 * current_gate)
            variance_score = variance_score * (0.08 + 0.92 * current_gate)
            combined = np.maximum.reduce([z_score, iqr_score, mad_score, variance_score, climate_score])
            sensor_scores.append(combined)
            components[f"{sensor}_zscore"] = z_score
            components[f"{sensor}_iqr"] = iqr_score
            components[f"{sensor}_rolling_mad"] = mad_score
            components[f"{sensor}_climatology"] = climate_score
        all_sensor = np.vstack(sensor_scores)
        score = np.clip(np.max(all_sensor, axis=0) + 0.10 * np.median(all_sensor, axis=0), 0, 1)
        return score.astype("float32"), components


class MLDetector:
    """Isolation Forest + One-Class SVM on robust-scaled engineered features."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.scaler = RobustScaler(quantile_range=(10, 90))
        self.isolation_forest = IsolationForest(
            n_estimators=180,
            max_samples="auto",
            contamination="auto",
            random_state=seed,
            n_jobs=-1,
        )
        self.ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.025, cache_size=500)

    def fit(self, features: pd.DataFrame, normal_mask: np.ndarray) -> "MLDetector":
        # Raw seasonal levels and cyclical coordinates make a tree call an unseen
        # season anomalous. Use invariant residual/dynamics features instead.
        self.feature_names = [
            c for c in features.columns
            if c == "missing_count"
            or c in {"dew_point_depression", "heat_humidity_interaction"}
            or c.endswith("_missing")
            or c.endswith("_delta_1h")
            or c.endswith("_unchanged_run")
            or c.endswith("_climatology_residual")
            or c.endswith("_climatology_z")
            or c.endswith("_z_24h")
            or c.endswith("_std_3h")
        ]
        x = features.loc[normal_mask, self.feature_names].to_numpy(dtype=np.float32)
        xs = self.scaler.fit_transform(x)
        self.isolation_forest.fit(xs)
        # O(n^2) OCSVM fit is bounded for edge-pipeline reproducibility.
        rng = np.random.default_rng(self.seed)
        if len(xs) > 3200:
            idx = np.sort(rng.choice(len(xs), 3200, replace=False))
            svm_x = xs[idx]
        else:
            svm_x = xs
        self.ocsvm.fit(svm_x)
        self.if_reference = -self.isolation_forest.decision_function(xs)
        self.svm_reference = -self.ocsvm.decision_function(xs)
        return self

    def score(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = features[self.feature_names].to_numpy(dtype=np.float32)
        xs = self.scaler.transform(x)
        if_raw = -self.isolation_forest.decision_function(xs)
        svm_raw = -self.ocsvm.decision_function(xs)
        if_score = _linear_tail_score(if_raw, self.if_reference)
        svm_score = _linear_tail_score(svm_raw, self.svm_reference)
        score = np.clip(0.62 * if_score + 0.38 * svm_score, 0, 1)
        return score.astype("float32"), if_score.astype("float32"), svm_score.astype("float32")

    def save(self, path: Path) -> None:
        joblib.dump(self, path, compress=3)
