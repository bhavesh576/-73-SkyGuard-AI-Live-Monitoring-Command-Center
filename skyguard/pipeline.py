"""End-to-end reproducible training, evaluation and artifact pipeline."""
from __future__ import annotations

import base64
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import SkyGuardConfig
from .data_generator import save_synthetic_data
from .detectors import MLDetector, PhysicsRuleDetector, StatisticalDetector
from .edge import export_edge_bundle
from .explainability import build_shap_explanations
from .features import ClimatologyResidualizer, engineer_features
from .health import compute_sensor_health
from .imputation import impute_detected_anomalies
from .lstm_autoencoder import LSTMAnomalyDetector
from .root_cause import RootCauseClassifier
from .visualization import create_all_plots


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "rows": int(len(y_true)),
        "anomaly_rows": int(np.sum(y_true)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "false_alarm_rate": float(fp / max(fp + tn, 1)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _select_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, dict[str, float]]:
    """Select once on validation data; test data remains untouched.

    AWS quality control is safety-sensitive, so the operating point maximizes F1
    among candidates achieving at least 99% validation recall. If no candidate can
    satisfy that service objective, ordinary maximum-F1 selection is used.
    """
    candidates = np.arange(18.0, 82.01, 0.25)
    rows = []
    for threshold in candidates:
        pred = scores >= threshold
        rows.append(
            {
                "f1": float(f1_score(y_true, pred, zero_division=0)),
                "recall": float(recall_score(y_true, pred, zero_division=0)),
                "precision": float(precision_score(y_true, pred, zero_division=0)),
                "threshold": float(threshold),
            }
        )
    eligible = [row for row in rows if row["recall"] >= 0.99]
    pool = eligible or rows
    best = max(pool, key=lambda row: (row["f1"], row["precision"], row["threshold"]))
    return best["threshold"], {k: best[k] for k in ("f1", "recall", "precision")}


def _severity(scores: np.ndarray, threshold: float) -> np.ndarray:
    conditions = [scores >= 85, scores >= max(70, threshold + 15), scores >= threshold]
    return np.select(conditions, ["CRITICAL", "HIGH", "MEDIUM"], default="NORMAL")


def _export_root_cause_onnx(classifier: RootCauseClassifier, edge_dir: Path) -> str:
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType

        model = convert_sklearn(
            classifier.model,
            initial_types=[("features", FloatTensorType([None, len(classifier.feature_names)]))],
            target_opset=17,
            options={id(classifier.model): {"zipmap": False}},
        )
        path = edge_dir / "root_cause_random_forest.onnx"
        path.write_bytes(model.SerializeToString())
        return f"Exported ({path.stat().st_size / 1024:.1f} KB)"
    except Exception as exc:
        return f"Export skipped: {type(exc).__name__}: {exc}"


def _img_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _build_static_report(
    cfg: SkyGuardConfig,
    metrics: dict[str, Any],
    health_summary: pd.DataFrame,
    anomaly_table: pd.DataFrame,
    plot_paths: list[Path],
) -> Path:
    test = metrics["detection"]["test"]
    edge = metrics["edge"]
    cards = "".join(
        f'<div class="card"><span>{label}</span><strong>{value}</strong></div>'
        for label, value in [
            ("Precision", f"{test['precision']:.3f}"),
            ("Recall", f"{test['recall']:.3f}"),
            ("F1", f"{test['f1']:.3f}"),
            ("ROC-AUC", f"{test['roc_auc']:.3f}"),
            ("Threshold", f"{metrics['detection']['threshold']:.1f}/100"),
            ("INT8 model", f"{edge['int8_model_size_kb']:.1f} KB"),
        ]
    )
    health_rows = "".join(
        f"<tr><td>{r.sensor.title()}</td><td>{r.current_health_score:.1f}</td><td>{r.health_trend_points_per_day:+.3f}/day</td><td>{'—' if pd.isna(r.days_until_maintenance) else str(r.days_until_maintenance) + ' days'}</td><td>{r.status}</td></tr>"
        for r in health_summary.itertuples()
    )
    preview_cols = ["timestamp", "severity", "anomaly_score", "root_cause", "root_cause_confidence", "explanation"]
    anomaly_rows = "".join(
        "<tr>" + "".join(f"<td>{str(v)[:220]}</td>" for v in row) + "</tr>"
        for row in anomaly_table[preview_cols].head(12).itertuples(index=False, name=None)
    )
    images = "".join(
        f'<section><h2>{p.stem.replace("_", " ").title()}</h2><img src="{_img_data_uri(p)}" alt="{p.stem}"></section>'
        for p in plot_paths
    )
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>SkyGuard AI — Executed Results</title>
<style>
:root{{--navy:#071a2f;--cyan:#31d7e8;--red:#ff4b5c;--muted:#718096}}
*{{box-sizing:border-box}} body{{margin:0;background:#eef3f8;color:#172033;font:15px system-ui,-apple-system,Segoe UI,sans-serif}}
header{{background:linear-gradient(125deg,#061629,#103b5c);color:white;padding:38px max(5vw,28px)}}
header h1{{font-size:42px;margin:0 0 8px}} header b{{color:var(--cyan)}} header p{{max-width:900px;color:#c9d8e7}}
main{{max-width:1480px;margin:auto;padding:28px}} .cards{{display:grid;grid-template-columns:repeat(6,minmax(140px,1fr));gap:14px;margin-top:-52px;margin-bottom:24px}}
.card{{background:white;border-radius:14px;padding:18px;box-shadow:0 8px 25px #071a2f18;border-top:3px solid var(--cyan)}} .card span{{display:block;color:var(--muted);font-size:12px;text-transform:uppercase}} .card strong{{font-size:25px}}
section{{background:white;border-radius:16px;padding:22px;margin:20px 0;box-shadow:0 5px 18px #071a2f12}} h2{{color:var(--navy)}} img{{display:block;max-width:100%;height:auto;margin:auto}}
table{{border-collapse:collapse;width:100%;font-size:13px}} th,td{{border-bottom:1px solid #e2e8f0;text-align:left;padding:9px;vertical-align:top}} th{{background:#071a2f;color:white;position:sticky;top:0}} .scroll{{overflow:auto;max-height:480px}}
.meta{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}} code{{background:#edf2f7;padding:2px 5px;border-radius:4px}}
@media(max-width:900px){{.cards{{grid-template-columns:repeat(2,1fr)}}.meta{{grid-template-columns:1fr}}}}
</style></head><body>
<header><h1>SKYGUARD <b>AI</b></h1><h3>Intelligent Real-Time AWS Anomaly Detection</h3><p>Executed, reproducible prototype for {cfg.city}. Metrics below are from the untouched final 30% of 8,760 hourly records; the operating threshold was selected only on the preceding validation segment.</p></header>
<main><div class="cards">{cards}</div>
<section><h2>Evaluation protocol</h2><div class="meta"><p><b>Train:</b> first 55%, normal rows only<br><b>Validation:</b> next 15%, threshold selection<br><b>Test:</b> final 30%, locked evaluation</p><p><b>Hybrid:</b> Physics 30% · Statistical 22% · IF+OCSVM 23% · LSTM AE 25%</p><p><b>Test confusion:</b> TN {test['tn']:,} · FP {test['fp']:,}<br>FN {test['fn']:,} · TP {test['tp']:,}</p></div></section>
<section><h2>Sensor Health & Predictive Maintenance</h2><table><thead><tr><th>Sensor</th><th>Health</th><th>Trend</th><th>Maintenance ETA</th><th>Status</th></tr></thead><tbody>{health_rows}</tbody></table></section>
<section><h2>Sample Explainable Alerts</h2><div class="scroll"><table><thead><tr>{''.join(f'<th>{c.replace("_"," ").title()}</th>' for c in preview_cols)}</tr></thead><tbody>{anomaly_rows}</tbody></table></div></section>
{images}
<section><h2>Edge evidence</h2><p>Measured desktop ONNX latency: <b>{edge['desktop_onnxruntime_latency_ms']} ms</b>; INT8 artifact: <b>{edge['int8_model_size_kb']} KB</b>; estimated ESP32-S3 active draw: <b>{edge['esp32_s3_estimated_active_power_mw']} mW</b>. ESP32 values are clearly identified as engineering estimates pending board validation.</p><p>Full machine-readable evidence: <code>results/metrics.json</code> and <code>edge/edge_benchmark.json</code>.</p></section>
</main></body></html>"""
    path = cfg.results_dir / "skyguard_report.html"
    path.write_text(html, encoding="utf-8")
    return path


def run_pipeline(config: SkyGuardConfig | None = None) -> dict[str, Any]:
    cfg = config or SkyGuardConfig()
    cfg.ensure_directories()
    started = time.perf_counter()
    print("[1/9] Generating 8,760 labelled Pune AWS records ...", flush=True)
    raw = save_synthetic_data(cfg)
    features = engineer_features(raw)

    n = len(raw)
    train_end = int(cfg.train_fraction * n)
    validation_end = int((cfg.train_fraction + cfg.validation_fraction) * n)
    positions = np.arange(n)
    y = raw["is_anomaly"].to_numpy(dtype=int)
    train_normal = (positions < train_end) & (y == 0)
    validation_mask = (positions >= train_end) & (positions < validation_end)
    test_mask = positions >= validation_end
    climatology = ClimatologyResidualizer()
    features = climatology.fit_transform(features, train_normal)
    features.to_parquet(cfg.data_dir / "engineered_features.parquet", index=False)

    print(f"[2/9] Fitting physics/statistical/ML layers on {train_normal.sum():,} clean rows ...", flush=True)
    physics = PhysicsRuleDetector(cfg)
    statistical = StatisticalDetector().fit(features, train_normal)
    ml_detector = MLDetector(cfg.seed).fit(features, train_normal)
    physics_score, physics_reason = physics.score(raw, features)
    statistical_score, _ = statistical.score(features)
    ml_score, if_score, ocsvm_score = ml_detector.score(features)

    print("[3/9] Training compact LSTM sequence autoencoder ...", flush=True)
    lstm = LSTMAnomalyDetector(cfg.sequence_length, cfg.lstm_hidden_size, cfg.seed)
    training = lstm.fit(features, train_normal, cfg.lstm_epochs, cfg.lstm_batch_size)
    deep_score_raw, reconstruction_error = lstm.score(features)
    # Sequence windows correctly retain context, but a recovered sensor should not
    # generate 23 tail alerts after one spike. Current-sample relevance gates the
    # LSTM error while retaining temporal reconstruction as the actual layer score.
    climate_relevance = np.maximum.reduce([
        np.clip((np.abs(features["temperature_climatology_z"].to_numpy()) - 2.0) / 2.5, 0, 1),
        np.clip((np.abs(features["humidity_climatology_z"].to_numpy()) - 2.0) / 2.5, 0, 1),
        np.clip((np.abs(features["pressure_climatology_z"].to_numpy()) - 3.0) / 3.0, 0, 1),
    ])
    frozen_relevance = np.maximum.reduce([
        np.clip(features[f"{s}_unchanged_run"].to_numpy() / 5.0, 0, 1) for s in ("temperature", "pressure", "humidity")
    ])
    missing_relevance = raw[["temperature", "pressure", "humidity"]].isna().any(axis=1).to_numpy(dtype=float)
    current_relevance = np.maximum.reduce([climate_relevance, frozen_relevance, missing_relevance, physics_score])
    deep_score = deep_score_raw * (0.05 + 0.95 * current_relevance)

    weights = cfg.detection_weights
    layer_stack = np.vstack([physics_score, statistical_score, ml_score, deep_score])
    sorted_layers = np.sort(layer_stack, axis=0)
    weighted_vote = (
        weights["physics"] * physics_score
        + weights["statistical"] * statistical_score
        + weights["ml"] * ml_score
        + weights["deep_learning"] * deep_score
    )
    # A small consensus term rewards independent agreement without allowing one
    # hypersensitive model to dominate the weighted vote.
    consensus_bonus = np.where(sorted_layers[-2] >= 0.35, 0.12 * sorted_layers[-2], 0.0)
    ensemble = 100.0 * np.clip(weighted_vote + consensus_bonus, 0, 1)
    # Deterministic safety interlocks preserve hard physical guarantees even when a
    # communications gap has little statistical/LSTM evidence after interpolation.
    critical_missing = raw[["temperature", "pressure", "humidity"]].isna().any(axis=1).to_numpy()
    critical_physics = (
        (features["temperature"].to_numpy() > 50)
        | ((features["temperature"].to_numpy() > 38) & (features["humidity"].to_numpy() > 90))
    )
    confirmed_frozen = np.maximum.reduce([
        features[f"{s}_unchanged_run"].to_numpy() for s in ("temperature", "pressure", "humidity")
    ]) >= 3
    ensemble[critical_missing] = np.maximum(ensemble[critical_missing], 70.0)
    ensemble[critical_physics] = np.maximum(ensemble[critical_physics], 85.0)
    ensemble[confirmed_frozen] = np.maximum(ensemble[confirmed_frozen], 65.0)
    threshold, validation_selection = _select_threshold(y[validation_mask], ensemble[validation_mask])
    detected = ensemble >= threshold
    severity = _severity(ensemble, threshold)

    predictions = raw.copy()
    predictions["split"] = np.select(
        [positions < train_end, positions < validation_end], ["train", "validation"], default="test"
    )
    predictions["physics_score"] = np.round(physics_score * 100, 3)
    predictions["physics_reason"] = physics_reason
    predictions["statistical_score"] = np.round(statistical_score * 100, 3)
    predictions["isolation_forest_score"] = np.round(if_score * 100, 3)
    predictions["one_class_svm_score"] = np.round(ocsvm_score * 100, 3)
    predictions["ml_score"] = np.round(ml_score * 100, 3)
    predictions["deep_learning_score"] = np.round(deep_score * 100, 3)
    predictions["lstm_reconstruction_error"] = reconstruction_error
    predictions["anomaly_score"] = np.round(ensemble, 3)
    predictions["detected_anomaly"] = detected.astype("int8")
    predictions["severity"] = severity

    print(f"[4/9] Validation threshold selected: {threshold:.2f}/100; evaluating locked test split ...", flush=True)
    layer_auc = {}
    for name, score in {
        "physics": physics_score,
        "statistical": statistical_score,
        "isolation_forest_plus_ocsvm": ml_score,
        "lstm_autoencoder": deep_score,
        "weighted_ensemble": ensemble / 100.0,
    }.items():
        layer_auc[name] = float(roc_auc_score(y[test_mask], score[test_mask]))

    detection_metrics = {
        "threshold": threshold,
        "threshold_selection": "maximum F1 subject to >=99% recall on validation split only",
        "validation_at_selected_threshold": _binary_metrics(y[validation_mask], detected[validation_mask], ensemble[validation_mask] / 100),
        "test": _binary_metrics(y[test_mask], detected[test_mask], ensemble[test_mask] / 100),
        "full_year": _binary_metrics(y, detected, ensemble / 100),
        "test_layer_roc_auc": layer_auc,
        "weights": weights,
    }

    print("[5/9] Training/evaluating Random Forest root-cause classifier ...", flush=True)
    root_x = features.copy()
    for col in [
        "physics_score", "statistical_score", "isolation_forest_score", "one_class_svm_score",
        "ml_score", "deep_learning_score", "lstm_reconstruction_error", "anomaly_score",
    ]:
        root_x[col] = predictions[col].to_numpy(dtype=np.float32)
    root_classifier = RootCauseClassifier(cfg.seed)
    root_eval = root_classifier.fit_evaluate(root_x, raw["anomaly_type"])
    root_causes = np.full(n, "NORMAL", dtype=object)
    root_confidence = np.zeros(n, dtype=float)
    detected_idx = predictions.index[detected]
    if len(detected_idx):
        causes, confidence = root_classifier.predict(root_x.loc[detected_idx])
        root_causes[detected] = causes
        root_confidence[detected] = confidence
        explanations, shap_values, shap_importance = build_shap_explanations(
            root_classifier,
            root_x.loc[detected_idx],
            raw,
            causes,
            confidence,
        )
    else:
        explanations, shap_values = [], pd.DataFrame()
        shap_importance = pd.DataFrame({"feature": root_x.columns, "mean_abs_shap": 0.0})
    all_explanations = np.full(n, "No anomaly detected.", dtype=object)
    all_explanations[detected] = explanations
    predictions["root_cause"] = root_causes
    predictions["root_cause_confidence"] = np.round(root_confidence * 100, 2)
    predictions["explanation"] = all_explanations

    print("[6/9] Computing health forecasts and Kalman/interpolation corrections ...", flush=True)
    health, health_summary = compute_sensor_health(raw, features, ensemble)
    imputed, _ = impute_detected_anomalies(raw, features, detected, root_causes)

    # Persist data/model evidence before optional exports and graphics.
    predictions.to_csv(cfg.results_dir / "predictions.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    anomaly_table = predictions.loc[detected].copy().sort_values(["anomaly_score", "timestamp"], ascending=[False, True])
    anomaly_table.to_csv(cfg.results_dir / "anomaly_table.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    imputed.to_csv(cfg.results_dir / "imputed_data.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    health.to_csv(cfg.results_dir / "sensor_health_timeseries.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    health_summary.to_csv(cfg.results_dir / "sensor_health_summary.csv", index=False)
    shap_values.to_csv(cfg.results_dir / "anomaly_shap_values.csv", index=True, index_label="row_index")
    shap_importance.to_csv(cfg.results_dir / "shap_feature_importance.csv", index=False)

    joblib.dump({"climatology": climatology, "physics": physics, "statistical": statistical, "ml": ml_detector}, cfg.model_dir / "hybrid_layers.joblib", compress=3)
    root_classifier.save(cfg.model_dir / "root_cause_random_forest.joblib")
    lstm.save(cfg.model_dir / "lstm_autoencoder_state.pt", cfg.model_dir / "lstm_metadata.json")

    print("[7/9] Exporting and benchmarking ONNX/INT8 edge bundle ...", flush=True)
    edge = export_edge_bundle(lstm, cfg.edge_dir)
    edge["root_cause_onnx"] = _export_root_cause_onnx(root_classifier, cfg.edge_dir)
    (cfg.edge_dir / "edge_benchmark.json").write_text(json.dumps(_json_safe(edge), indent=2), encoding="utf-8")

    metrics: dict[str, Any] = {
        "run": {
            "timestamp_utc": pd.Timestamp.utcnow().isoformat(),
            "seed": cfg.seed,
            "city": cfg.city,
            "rows": n,
            "normal_rows": int((y == 0).sum()),
            "anomaly_rows": int((y == 1).sum()),
            "anomaly_distribution": raw["anomaly_type"].value_counts().to_dict(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "total_runtime_seconds": None,
        },
        "protocol": {
            "train_rows": train_end,
            "clean_training_rows": int(train_normal.sum()),
            "validation_rows": int(validation_mask.sum()),
            "test_rows": int(test_mask.sum()),
            "data_leakage_control": "unsupervised layers trained only on normal rows in first 55%; threshold fixed on next 15%; metrics on untouched final 30%",
        },
        "detection": detection_metrics,
        "lstm_training": asdict(training),
        "root_cause": asdict(root_eval),
        "sensor_health": health_summary.to_dict(orient="records"),
        "edge": edge,
    }

    print("[8/9] Rendering evaluation, explainability, health and imputation plots ...", flush=True)
    plot_paths = create_all_plots(predictions, metrics, imputed, health, shap_importance, cfg.assets_dir)
    metrics["run"]["total_runtime_seconds"] = round(time.perf_counter() - started, 3)
    metrics_path = cfg.results_dir / "metrics.json"
    metrics_path.write_text(json.dumps(_json_safe(metrics), indent=2), encoding="utf-8")
    report_path = _build_static_report(cfg, metrics, health_summary, anomaly_table, plot_paths)

    summary = {
        "test_metrics": detection_metrics["test"],
        "root_cause_accuracy": root_eval.accuracy,
        "root_cause_macro_f1": root_eval.macro_f1,
        "threshold": threshold,
        "alerts": int(detected.sum()),
        "report": str(report_path),
        "runtime_seconds": metrics["run"]["total_runtime_seconds"],
    }
    (cfg.results_dir / "run_summary.json").write_text(json.dumps(_json_safe(summary), indent=2), encoding="utf-8")
    print("[9/9] COMPLETE", flush=True)
    print(json.dumps(_json_safe(summary), indent=2), flush=True)
    return metrics
