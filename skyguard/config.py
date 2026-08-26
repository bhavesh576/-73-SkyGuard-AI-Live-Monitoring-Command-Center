"""Central, reproducible configuration for SkyGuard AI."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class SkyGuardConfig:
    """Pipeline configuration.

    Defaults model an AWS near Pune, Maharashtra.  Station pressure is used (rather
    than sea-level pressure), so altitude is part of the physical sanity check.
    """

    seed: int = 42
    city: str = "Pune, Maharashtra"
    latitude: float = 18.5204
    longitude: float = 73.8567
    altitude_m: float = 560.0
    start: str = "2025-01-01 00:00:00"
    periods: int = 8760
    frequency: str = "h"

    train_fraction: float = 0.55
    validation_fraction: float = 0.15
    sequence_length: int = 24
    lstm_hidden_size: int = 12
    lstm_epochs: int = 10
    lstm_batch_size: int = 128
    detection_weights: dict[str, float] = field(
        default_factory=lambda: {
            "physics": 0.30,
            "statistical": 0.22,
            "ml": 0.23,
            "deep_learning": 0.25,
        }
    )

    root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def model_dir(self) -> Path:
        return self.root / "models"

    @property
    def edge_dir(self) -> Path:
        return self.root / "edge"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def assets_dir(self) -> Path:
        return self.root / "assets"

    def ensure_directories(self) -> None:
        for path in (self.data_dir, self.model_dir, self.edge_dir, self.results_dir, self.assets_dir):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def expected_station_pressure_hpa(self) -> float:
        # International Standard Atmosphere barometric formula.
        return 1013.25 * (1.0 - 2.25577e-5 * self.altitude_m) ** 5.25588
