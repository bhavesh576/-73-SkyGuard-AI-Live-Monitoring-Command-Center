"""Compact PyTorch LSTM autoencoder used by layer 4."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import copy
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

LSTM_FEATURES = [
    "temperature_climatology_z",
    "pressure_climatology_z",
    "humidity_climatology_z",
    "temperature_delta_1h",
    "pressure_delta_1h",
    "humidity_delta_1h",
    "dew_point_depression",
]


class LSTMAutoencoder(nn.Module):
    """Sequence-to-sequence autoencoder with a compact recurrent bottleneck."""

    def __init__(self, input_size: int, hidden_size: int = 12) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.encoder = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.encoder(x)
        context = hidden[-1].unsqueeze(1).repeat(1, x.shape[1], 1)
        decoded, _ = self.decoder(context)
        return self.output_layer(decoded)


def make_sequences(x: np.ndarray, sequence_length: int) -> tuple[np.ndarray, np.ndarray]:
    count = len(x) - sequence_length + 1
    if count <= 0:
        return np.empty((0, sequence_length, x.shape[1]), dtype=np.float32), np.empty(0, dtype=int)
    # Sliding-window view avoids Python loops, then copy gives Torch contiguous memory.
    view = np.lib.stride_tricks.sliding_window_view(x, sequence_length, axis=0)
    sequences = np.transpose(view, (0, 2, 1)).copy().astype(np.float32)
    ends = np.arange(sequence_length - 1, len(x), dtype=int)
    return sequences, ends


@dataclass
class LSTMTrainingResult:
    epochs: int
    final_loss: float
    best_loss: float
    train_sequences: int
    training_seconds: float


class LSTMAnomalyDetector:
    def __init__(self, sequence_length: int = 24, hidden_size: int = 12, seed: int = 42) -> None:
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.seed = seed
        self.device = torch.device("cpu")

    def _seed_all(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    def fit(
        self,
        features: pd.DataFrame,
        eligible_normal_mask: np.ndarray,
        epochs: int = 10,
        batch_size: int = 128,
    ) -> LSTMTrainingResult:
        self._seed_all()
        raw_x = features[LSTM_FEATURES].to_numpy(dtype=np.float32)
        train_rows = raw_x[eligible_normal_mask]
        self.mean = train_rows.mean(axis=0)
        self.std = train_rows.std(axis=0) + 1e-5
        x = (raw_x - self.mean) / self.std
        sequences, ends = make_sequences(x, self.sequence_length)
        # A training sequence is valid only if every source row is known normal.
        normal_counts = np.convolve(eligible_normal_mask.astype(np.int16), np.ones(self.sequence_length, dtype=np.int16), mode="valid")
        valid = normal_counts == self.sequence_length
        train_seq = sequences[valid]
        if len(train_seq) < 100:
            raise RuntimeError("Insufficient contiguous normal sequences for LSTM training")

        dataset = TensorDataset(torch.from_numpy(train_seq))
        generator = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
        self.model = LSTMAutoencoder(len(LSTM_FEATURES), self.hidden_size).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1.5e-3, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
        loss_fn = nn.MSELoss()
        best_loss = float("inf")
        best_state = None
        started = time.perf_counter()
        final_loss = float("nan")

        for _epoch in range(epochs):
            self.model.train()
            total, seen = 0.0, 0
            for (batch,) in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                output = self.model(batch)
                # Current reading matters most for real-time alerting; full sequence
                # reconstruction preserves temporal context.
                loss = 0.55 * loss_fn(output, batch) + 0.45 * loss_fn(output[:, -1], batch[:, -1])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total += float(loss.item()) * len(batch)
                seen += len(batch)
            final_loss = total / max(seen, 1)
            scheduler.step(final_loss)
            if final_loss < best_loss:
                best_loss = final_loss
                best_state = copy.deepcopy(self.model.state_dict())

        if best_state is not None:
            self.model.load_state_dict(best_state)
        elapsed = time.perf_counter() - started

        # Calibrate against errors of the same clean sequences used without labels.
        train_errors = self._sequence_errors(train_seq, batch_size=512)
        self.error_reference = train_errors
        return LSTMTrainingResult(epochs, final_loss, best_loss, len(train_seq), elapsed)

    def _sequence_errors(self, sequences: np.ndarray, batch_size: int = 512) -> np.ndarray:
        self.model.eval()
        errors: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(sequences), batch_size):
                batch = torch.from_numpy(sequences[start : start + batch_size]).to(self.device)
                output = self.model(batch)
                whole = torch.mean((output - batch) ** 2, dim=(1, 2))
                last = torch.mean((output[:, -1] - batch[:, -1]) ** 2, dim=1)
                errors.append((0.35 * whole + 0.65 * last).cpu().numpy())
        return np.concatenate(errors) if errors else np.empty(0, dtype=np.float32)

    def score(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        raw_x = features[LSTM_FEATURES].to_numpy(dtype=np.float32)
        x = (raw_x - self.mean) / self.std
        sequences, ends = make_sequences(x, self.sequence_length)
        errors = self._sequence_errors(sequences)
        lo, hi = np.quantile(self.error_reference, [0.94, 0.999])
        hi = max(float(hi), float(lo) + 1e-6)
        seq_score = np.clip((errors - lo) / (hi - lo), 0, 1)
        score = np.zeros(len(features), dtype=np.float32)
        raw_error = np.full(len(features), float(np.median(self.error_reference)), dtype=np.float32)
        score[ends] = seq_score.astype(np.float32)
        raw_error[ends] = errors.astype(np.float32)
        return score, raw_error

    def save(self, model_path: Path, metadata_path: Path) -> None:
        torch.save(self.model.state_dict(), model_path)
        metadata = {
            "input_features": LSTM_FEATURES,
            "sequence_length": self.sequence_length,
            "hidden_size": self.hidden_size,
            "normalization_mean": self.mean.tolist(),
            "normalization_std": self.std.tolist(),
            "error_quantiles": {
                "q94": float(np.quantile(self.error_reference, 0.94)),
                "q999": float(np.quantile(self.error_reference, 0.999)),
            },
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
