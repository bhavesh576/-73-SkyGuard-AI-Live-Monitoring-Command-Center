"""Realistic, labelled synthetic AWS data for an Indian monsoon climate."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .config import SkyGuardConfig

SENSOR_COLUMNS = ["temperature", "pressure", "humidity"]
ANOMALY_TYPES = [
    "SPIKE",
    "FROZEN_SENSOR",
    "DRIFT",
    "COMM_ERROR",
    "PHYSICS_VIOLATION",
    "NOISE",
]


def _ar1_noise(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    out = np.zeros(n, dtype=float)
    innovations = rng.normal(0.0, sigma, n)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + innovations[i]
    return out


def _smooth_weather_events(rng: np.random.Generator, n: int, count: int = 24) -> np.ndarray:
    """Gaussian synoptic/rain event field, strongest during monsoon."""
    x = np.arange(n)
    event = np.zeros(n)
    for _ in range(count):
        centre = int(rng.integers(0, n))
        width = float(rng.uniform(12, 72))
        amplitude = float(rng.uniform(2.0, 8.0))
        event += amplitude * np.exp(-0.5 * ((x - centre) / width) ** 2)
    return event


@dataclass
class _IntervalAllocator:
    """Allocates non-overlapping anomaly intervals with a safety margin."""

    n: int
    rng: np.random.Generator

    def __post_init__(self) -> None:
        self.occupied = np.zeros(self.n, dtype=bool)

    def take(self, length: int, zone: tuple[float, float] = (0.02, 0.98), margin: int = 24) -> np.ndarray:
        lo = max(margin, int(zone[0] * self.n))
        hi = min(self.n - length - margin, int(zone[1] * self.n) - length)
        for _ in range(3000):
            start = int(self.rng.integers(lo, max(lo + 1, hi + 1)))
            left, right = max(0, start - margin), min(self.n, start + length + margin)
            if not self.occupied[left:right].any():
                self.occupied[start : start + length] = True
                return np.arange(start, start + length)
        # Deterministic fallback keeps generation reliable with any seed. First
        # relax only the safety margin (never overlap actual anomaly samples).
        for relaxed_margin in (margin, 0):
            for start in range(lo, hi + 1):
                left = max(0, start - relaxed_margin)
                right = min(self.n, start + length + relaxed_margin)
                if not self.occupied[left:right].any():
                    self.occupied[start : start + length] = True
                    return np.arange(start, start + length)
        raise RuntimeError("Could not place a non-overlapping anomaly interval")


def generate_synthetic_data(config: SkyGuardConfig | None = None) -> pd.DataFrame:
    """Generate exactly 8,760 hourly records and inject six labelled fault modes.

    Randomness is seeded. Anomalies are placed in the training, validation and test
    parts of the year so both classification and truly held-out detection can be
    evaluated. Detection models are fitted on *normal rows only*.
    """
    cfg = config or SkyGuardConfig()
    rng = np.random.default_rng(cfg.seed)
    n = cfg.periods
    ts = pd.date_range(cfg.start, periods=n, freq=cfg.frequency)
    hour = ts.hour.to_numpy()
    doy = ts.dayofyear.to_numpy()

    # Pune-like climate: pre-monsoon heat peaks in May; diurnal max near 15:00.
    annual_temp = 4.8 * np.sin(2 * np.pi * (doy - 45) / 365.25)
    diurnal_temp = 4.2 * np.sin(2 * np.pi * (hour - 9) / 24)
    monsoon = ((ts.month >= 6) & (ts.month <= 9)).astype(float)
    winter = ((ts.month == 12) | (ts.month <= 2)).astype(float)
    cloud_events = _smooth_weather_events(rng, n)
    temperature = (
        25.4
        + annual_temp
        + diurnal_temp
        - 2.7 * monsoon
        - 0.45 * cloud_events * monsoon
        - 1.0 * winter
        + _ar1_noise(rng, n, 0.72, 0.65)
    )

    # Humidity is anti-correlated with daytime temperature and elevated in monsoon.
    humidity = (
        57.0
        - 0.78 * (temperature - 25.0)
        - 8.0 * np.sin(2 * np.pi * (hour - 9) / 24)
        + 24.0 * monsoon
        + 1.7 * cloud_events * monsoon
        + _ar1_noise(rng, n, 0.66, 1.8)
    )
    # Avoid a hard saturation plateau: a real capacitive RH sensor jitters slightly
    # near saturation rather than emitting dozens of bit-identical clipped values.
    humidity = np.where(humidity > 98.0, 97.5 + rng.normal(0.0, 0.28, n), humidity)
    humidity = np.clip(humidity, 22.0, 99.2)

    # Station pressure near the ISA value at 560 m, with synoptic and semi-diurnal waves.
    expected_p = cfg.expected_station_pressure_hpa
    pressure = (
        expected_p
        + 2.8 * np.cos(2 * np.pi * (doy - 15) / 365.25)
        + 0.65 * np.sin(4 * np.pi * hour / 24)
        - 0.32 * cloud_events
        + _ar1_noise(rng, n, 0.93, 0.28)
    )

    df = pd.DataFrame(
        {
            "timestamp": ts,
            "temperature": np.round(temperature, 3),
            "pressure": np.round(pressure, 3),
            "humidity": np.round(humidity, 3),
            "is_anomaly": 0,
            "anomaly_type": "NORMAL",
        }
    )
    allocator = _IntervalAllocator(n, rng)

    def label(idx: np.ndarray, anomaly_type: str) -> None:
        df.loc[idx, "is_anomaly"] = 1
        df.loc[idx, "anomaly_type"] = anomaly_type

    zones = [(0.05, 0.52), (0.56, 0.69), (0.72, 0.97)]

    # Reserve the long drift intervals first; short faults can then be packed around
    # them without overlap. Drift lasts 8-14 days and starts with a measurable bias.
    drift_specs = [
        ((0.09, 0.48), "temperature", 8.0),
        ((0.57, 0.69), "pressure", -13.0),
        ((0.75, 0.88), "humidity", 23.0),
        ((0.88, 0.98), "temperature", -9.0),
    ]
    for zone, sensor, end_bias in drift_specs:
        length = int(rng.integers(8 * 24, 14 * 24))
        idx = allocator.take(length, zone, margin=36)
        # A calibration event introduces an initial offset; that offset then drifts
        # linearly for weeks. Starting above sensor tolerance makes every labelled
        # row operationally actionable rather than labelling imperceptible bias.
        start_bias = np.sign(end_bias) * ({"temperature": 5.8, "pressure": 7.5, "humidity": 9.5}[sensor])
        bias = np.linspace(start_bias, end_bias, length)
        df.loc[idx, sensor] = df.loc[idx, sensor].to_numpy() + bias
        label(idx, "DRIFT")

    # (a) Sudden thermistor spikes to approximately 55 C.
    for zone, count in zip(zones, (7, 4, 10), strict=True):
        for _ in range(count):
            idx = allocator.take(1, zone, margin=8)
            df.loc[idx, "temperature"] = np.round(rng.uniform(53.5, 57.5), 3)
            label(idx, "SPIKE")

    # (b) Frozen values. Freeze one sensor, or all sensors for a logger latch-up.
    for zone, count in zip(zones, (3, 2, 4), strict=True):
        for k in range(count):
            length = int(rng.integers(18, 43))
            idx = allocator.take(length, zone, margin=18)
            sensor = SENSOR_COLUMNS[(k + zones.index(zone)) % len(SENSOR_COLUMNS)]
            df.loc[idx, sensor] = float(df.loc[idx[0] - 1, sensor])
            label(idx, "FROZEN_SENSOR")

    # (d) Full or partial telemetry dropouts.
    for zone, count in zip(zones, (4, 3, 5), strict=True):
        for k in range(count):
            length = int(rng.integers(4, 15))
            idx = allocator.take(length, zone, margin=10)
            sensors = SENSOR_COLUMNS if k % 3 else [SENSOR_COLUMNS[k % 3]]
            df.loc[idx, sensors] = np.nan
            label(idx, "COMM_ERROR")

    # (e) Dangerous psychrometric combination plus a deliberately falling pressure trend.
    for zone, count in zip(zones, (7, 4, 9), strict=True):
        for _ in range(count):
            length = int(rng.integers(2, 5))
            idx = allocator.take(length, zone, margin=9)
            df.loc[idx, "temperature"] = np.linspace(rng.uniform(39.5, 41.0), rng.uniform(41.0, 43.0), length)
            df.loc[idx, "humidity"] = rng.uniform(94.0, 99.0, length)
            p0 = float(df.loc[idx[0] - 1, "pressure"])
            df.loc[idx, "pressure"] = p0 - np.linspace(2.5, 7.5, length)
            label(idx, "PHYSICS_VIOLATION")

    # (f) High-variance electronic/EMI noise bursts.
    for zone, count in zip(zones, (4, 3, 5), strict=True):
        for _ in range(count):
            length = int(rng.integers(10, 25))
            idx = allocator.take(length, zone, margin=14)
            df.loc[idx, "temperature"] += rng.normal(0, 5.5, length)
            df.loc[idx, "pressure"] += rng.normal(0, 5.0, length)
            df.loc[idx, "humidity"] += rng.normal(0, 16.0, length)
            label(idx, "NOISE")

    # Stable schema and types are important for edge/data-pipeline consumers.
    df["is_anomaly"] = df["is_anomaly"].astype("int8")
    return df[["timestamp", *SENSOR_COLUMNS, "is_anomaly", "anomaly_type"]]


def save_synthetic_data(config: SkyGuardConfig | None = None) -> pd.DataFrame:
    cfg = config or SkyGuardConfig()
    cfg.ensure_directories()
    df = generate_synthetic_data(cfg)
    df.to_csv(cfg.data_dir / "synthetic_aws_data.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    return df


if __name__ == "__main__":
    frame = save_synthetic_data()
    print(frame["anomaly_type"].value_counts().to_string())
    print(f"Saved {len(frame):,} rows")
