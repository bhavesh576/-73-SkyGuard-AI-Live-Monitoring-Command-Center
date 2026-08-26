"""ONNX export, INT8 dynamic quantization and reproducible latency benchmarks."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time
import warnings

import numpy as np
import torch
from torch import nn

from .lstm_autoencoder import LSTMAnomalyDetector, LSTM_FEATURES


def _file_kb(path: Path) -> float:
    return path.stat().st_size / 1024.0 if path.exists() else 0.0


def _benchmark_torch(model: nn.Module, sample: torch.Tensor, repeats: int = 300) -> float:
    model.eval()
    with torch.inference_mode():
        for _ in range(20):
            model(sample)
        start = time.perf_counter()
        for _ in range(repeats):
            model(sample)
    return (time.perf_counter() - start) * 1000.0 / repeats


def export_edge_bundle(detector: LSTMAnomalyDetector, edge_dir: Path) -> dict[str, object]:
    """Export a compact recurrent model and benchmark on the current CPU.

    ONNX is the portable interchange artifact. The dynamically quantized TorchScript
    artifact demonstrates INT8 weight packing. ESP32 figures are explicitly estimates,
    not falsely presented as hardware measurements.
    """
    edge_dir.mkdir(parents=True, exist_ok=True)
    model = detector.model.cpu().eval()
    sample = torch.zeros(1, detector.sequence_length, len(LSTM_FEATURES), dtype=torch.float32)

    float_path = edge_dir / "lstm_autoencoder_fp32.onnx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model,
            sample,
            str(float_path),
            input_names=["sequence"],
            output_names=["reconstruction"],
            dynamic_axes={"sequence": {0: "batch"}, "reconstruction": {0: "batch"}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    quantized_torch = torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(model), {nn.LSTM, nn.Linear}, dtype=torch.qint8
    ).eval()
    quant_torch_path = edge_dir / "lstm_autoencoder_int8_torchscript.pt"
    try:
        scripted = torch.jit.script(quantized_torch)
    except Exception:
        scripted = torch.jit.trace(quantized_torch, sample)
    scripted.save(str(quant_torch_path))

    quant_onnx_path = edge_dir / "lstm_autoencoder_int8.onnx"
    quantization_note = "INT8 ONNX dynamic weight quantization completed"
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(float_path), str(quant_onnx_path), weight_type=QuantType.QInt8)
    except Exception as exc:  # Keep the TorchScript INT8 deliverable if an ORT build lacks LSTM support.
        quantization_note = f"ONNX INT8 unavailable ({type(exc).__name__}); TorchScript INT8 is valid"
        quant_onnx_path = quant_torch_path

    torch_fp_ms = _benchmark_torch(model, sample)
    torch_int8_ms = _benchmark_torch(quantized_torch, sample)
    ort_ms = None
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(float_path), providers=["CPUExecutionProvider"])
        sample_np = sample.numpy()
        for _ in range(20):
            session.run(None, {"sequence": sample_np})
        started = time.perf_counter()
        repeats = 500
        for _ in range(repeats):
            session.run(None, {"sequence": sample_np})
        ort_ms = (time.perf_counter() - started) * 1000.0 / repeats
    except Exception:
        ort_ms = None

    h = detector.hidden_size
    inputs = len(LSTM_FEATURES)
    seq = detector.sequence_length
    # Approximate multiply-accumulate count for encoder, decoder and output projection.
    macs_per_step = 4 * h * (inputs + h) + 4 * h * (h + h) + h * inputs
    macs = int(seq * macs_per_step)
    # Conservative ESP32-S3 estimate at ~8 MMAC/s effective recurrent throughput.
    esp32_latency_ms = macs / 8_000_000 * 1000.0
    active_power_mw = 3.3 * 0.080 * 1000.0  # 80 mA at 3.3 V while inferencing.
    energy_mj = active_power_mw * esp32_latency_ms / 1000.0
    hourly_average_mw = energy_mj / (60 * 60)  # mJ/hour numerically equals mW seconds/hour.

    result: dict[str, object] = {
        "format": "ONNX opset 17 + INT8 dynamically quantized TorchScript/ONNX",
        "input_shape": [1, detector.sequence_length, len(LSTM_FEATURES)],
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "estimated_macs_per_inference": macs,
        "fp32_onnx_size_kb": round(_file_kb(float_path), 2),
        "int8_model_size_kb": round(_file_kb(quant_onnx_path), 2),
        "size_reduction_percent": round(100 * (1 - _file_kb(quant_onnx_path) / max(_file_kb(float_path), 1e-9)), 2),
        "desktop_pytorch_fp32_latency_ms": round(torch_fp_ms, 4),
        "desktop_pytorch_int8_latency_ms": round(torch_int8_ms, 4),
        "desktop_onnxruntime_latency_ms": None if ort_ms is None else round(ort_ms, 4),
        "esp32_s3_estimated_latency_ms": round(esp32_latency_ms, 3),
        "esp32_s3_estimated_active_power_mw": round(active_power_mw, 1),
        "esp32_s3_estimated_energy_per_inference_mj": round(energy_mj, 3),
        "esp32_s3_hourly_sampling_average_compute_power_mw": round(hourly_average_mw, 6),
        "esp32_constraints": {
            "target": "ESP32-S3, 240 MHz, >=512 KB SRAM (PSRAM recommended)",
            "flash_fit": _file_kb(quant_onnx_path) < 1024,
            "ram_plan": "24x7 int8 ring buffer (168 B) + recurrent state + tensor arena; keep full sklearn ensemble in gateway/cloud",
            "runtime_path": "Convert ONNX ops to TensorFlow Lite Micro/ESP-DL kernels for firmware; ONNX is the checked interchange artifact",
        },
        "quantization_note": quantization_note,
        "benchmark_note": "Desktop latency measured in this run; ESP32 latency/power are engineering estimates and require board validation.",
    }
    (edge_dir / "edge_benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
