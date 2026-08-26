from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_executed_detection_metrics_are_consistent() -> None:
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    test = metrics["detection"]["test"]
    tn, fp = test["confusion_matrix"][0]
    fn, tp = test["confusion_matrix"][1]
    assert tn + fp + fn + tp == test["rows"] == 2628
    assert tp + fn == test["anomaly_rows"]
    assert test["f1"] >= 0.90
    assert test["roc_auc"] >= 0.95
    assert 0 <= metrics["detection"]["threshold"] <= 100


def test_csv_outputs_and_explanations() -> None:
    data = pd.read_csv(ROOT / "data" / "synthetic_aws_data.csv")
    predictions = pd.read_csv(ROOT / "results" / "predictions.csv")
    anomalies = pd.read_csv(ROOT / "results" / "anomaly_table.csv")
    imputed = pd.read_csv(ROOT / "results" / "imputed_data.csv")
    assert len(data) == len(predictions) == len(imputed) == 8760
    assert anomalies["detected_anomaly"].eq(1).all()
    assert anomalies["explanation"].str.startswith("Anomaly detected:").all()
    assert anomalies["explanation"].str.contains("SHAP's strongest").all()


def test_edge_bundle_is_real_and_small() -> None:
    edge = json.loads((ROOT / "edge" / "edge_benchmark.json").read_text())
    assert (ROOT / "edge" / "lstm_autoencoder_fp32.onnx").exists()
    assert (ROOT / "edge" / "lstm_autoencoder_int8.onnx").exists()
    assert edge["parameter_count"] < 10_000
    assert edge["int8_model_size_kb"] < 100
    assert edge["desktop_onnxruntime_latency_ms"] > 0
    assert edge["esp32_constraints"]["flash_fit"] is True
