from __future__ import annotations

import numpy as np

from skyguard.config import SkyGuardConfig
from skyguard.data_generator import ANOMALY_TYPES, generate_synthetic_data
from skyguard.features import ClimatologyResidualizer, dew_point_celsius, engineer_features


def test_generator_contract_and_fault_coverage() -> None:
    cfg = SkyGuardConfig(seed=42)
    frame = generate_synthetic_data(cfg)
    assert frame.shape == (8760, 6)
    assert list(frame.columns) == [
        "timestamp", "temperature", "pressure", "humidity", "is_anomaly", "anomaly_type"
    ]
    assert set(ANOMALY_TYPES).issubset(set(frame["anomaly_type"]))
    assert frame["timestamp"].is_monotonic_increasing
    assert frame["timestamp"].is_unique
    assert frame["is_anomaly"].isin([0, 1]).all()


def test_generator_is_reproducible() -> None:
    a = generate_synthetic_data(SkyGuardConfig(seed=42))
    b = generate_synthetic_data(SkyGuardConfig(seed=42))
    assert a.equals(b)


def test_features_are_finite_and_causal_contract_exists() -> None:
    frame = generate_synthetic_data(SkyGuardConfig(seed=42))
    features = engineer_features(frame)
    assert len(features) == 8760
    assert np.isfinite(features.to_numpy()).all()
    for sensor in ("temperature", "pressure", "humidity"):
        for window in (3, 6, 24):
            assert f"{sensor}_mean_{window}h" in features
            assert f"{sensor}_std_{window}h" in features
        assert f"{sensor}_delta_1h" in features
        assert f"{sensor}_z_24h" in features
    assert {"dew_point", "corr_drift_temp_humidity", "hour_sin", "season_cos"}.issubset(features.columns)


def test_climatology_adds_fixed_residual_channels() -> None:
    frame = generate_synthetic_data(SkyGuardConfig(seed=42))
    features = engineer_features(frame)
    mask = (np.arange(len(frame)) < 4000) & frame["is_anomaly"].eq(0).to_numpy()
    augmented = ClimatologyResidualizer().fit_transform(features, mask)
    for sensor in ("temperature", "pressure", "humidity"):
        assert f"{sensor}_climatology_z" in augmented
        assert np.isfinite(augmented[f"{sensor}_climatology_z"]).all()


def test_dew_point_does_not_exceed_temperature_for_valid_rh() -> None:
    import pandas as pd

    temperature = pd.Series([10.0, 25.0, 40.0])
    humidity = pd.Series([40.0, 75.0, 100.0])
    dew = dew_point_celsius(temperature, humidity)
    assert (dew <= temperature + 1e-6).all()
    assert abs(dew.iloc[-1] - 40.0) < 0.05
