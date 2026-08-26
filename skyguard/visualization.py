"""Publication-ready static plots used by the dashboard and generated report."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

COLORS = {"navy": "#071A2F", "cyan": "#31D7E8", "red": "#FF4B5C", "green": "#32D296", "amber": "#FFB020"}


def _style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "#F7FAFC", "font.size": 10})


def create_all_plots(
    predictions: pd.DataFrame,
    metrics: dict,
    imputed: pd.DataFrame,
    health: pd.DataFrame,
    shap_importance: pd.DataFrame,
    assets_dir: Path,
) -> list[Path]:
    _style()
    assets_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    ts = pd.to_datetime(predictions["timestamp"])
    actual = predictions["is_anomaly"].astype(bool).to_numpy()
    detected = predictions["detected_anomaly"].astype(bool).to_numpy()

    # Full-year parameter traces with detected points highlighted.
    fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True)
    units = {"temperature": "°C", "pressure": "hPa", "humidity": "%"}
    for ax, sensor in zip(axes, units, strict=True):
        ax.plot(ts, predictions[sensor], color=COLORS["navy"], linewidth=0.65, alpha=0.78, label="Reading")
        ax.scatter(ts[detected], predictions.loc[detected, sensor], s=11, color=COLORS["red"], alpha=0.75, label="SkyGuard alert")
        ax.set_ylabel(f"{sensor.title()} ({units[sensor]})")
        ax.legend(loc="upper right", fontsize=8)
    axes[0].set_title("SkyGuard AI — Full-Year AWS Monitor (red = detected anomaly)", weight="bold")
    axes[-1].set_xlabel("Timestamp")
    fig.tight_layout()
    path = assets_dir / "timeseries_anomalies.png"
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig); paths.append(path)

    # Held-out detection confusion matrix and ROC/PR curves.
    split = predictions["split"].eq("test").to_numpy()
    y_true = predictions.loc[split, "is_anomaly"].to_numpy()
    y_pred = predictions.loc[split, "detected_anomaly"].to_numpy()
    y_score = predictions.loc[split, "anomaly_score"].to_numpy() / 100.0
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=["Normal", "Anomaly"], cmap="Blues", colorbar=False, ax=axes[0])
    axes[0].set_title("Held-out Confusion Matrix")
    RocCurveDisplay.from_predictions(y_true, y_score, color=COLORS["cyan"], ax=axes[1])
    axes[1].plot([0, 1], [0, 1], "--", color="#98A2B3")
    axes[1].set_title("ROC Curve")
    PrecisionRecallDisplay.from_predictions(y_true, y_score, color=COLORS["red"], ax=axes[2])
    axes[2].set_title("Precision–Recall Curve")
    fig.tight_layout()
    path = assets_dir / "model_performance.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig); paths.append(path)

    # Layer score distributions demonstrate complementary ensemble behavior.
    layer_cols = ["physics_score", "statistical_score", "ml_score", "deep_learning_score", "anomaly_score"]
    long = predictions[layer_cols + ["is_anomaly"]].melt(id_vars="is_anomaly", var_name="Layer", value_name="Score")
    long["Ground truth"] = long["is_anomaly"].map({0: "Normal", 1: "Anomaly"})
    fig, ax = plt.subplots(figsize=(13, 5.2))
    sns.boxplot(data=long, x="Layer", y="Score", hue="Ground truth", showfliers=False, palette=["#A8B3C3", COLORS["red"]], ax=ax)
    ax.set_xticklabels(["Physics", "Statistical", "IF + OCSVM", "LSTM AE", "Weighted ensemble"])
    ax.set_title("Four-Layer Complementarity", weight="bold")
    fig.tight_layout()
    path = assets_dir / "layer_score_distributions.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig); paths.append(path)

    # Root-cause confusion matrix.
    rc = metrics["root_cause"]
    cm = np.asarray(rc["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="mako", xticklabels=rc["labels"], yticklabels=rc["labels"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Root-Cause Classifier — Held-out Evaluation", weight="bold")
    plt.xticks(rotation=35, ha="right"); plt.yticks(rotation=0)
    fig.tight_layout()
    path = assets_dir / "root_cause_confusion_matrix.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig); paths.append(path)

    # Select a window around the first sizeable imputed block.
    mask_cols = [c for c in imputed.columns if c.endswith("_was_imputed")]
    combined_mask = imputed[mask_cols].any(axis=1).to_numpy()
    centres = np.flatnonzero(combined_mask)
    centre = int(centres[len(centres) // 2]) if len(centres) else len(imputed) // 2
    lo, hi = max(0, centre - 36), min(len(imputed), centre + 48)
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    its = pd.to_datetime(imputed["timestamp"])
    for ax, sensor in zip(axes, ["temperature", "pressure", "humidity"], strict=True):
        ax.plot(its.iloc[lo:hi], imputed[f"raw_{sensor}"].iloc[lo:hi], "o-", ms=2.5, lw=1, alpha=0.65, label="Raw")
        ax.plot(its.iloc[lo:hi], imputed[f"imputed_{sensor}"].iloc[lo:hi], color=COLORS["green"], lw=2, label="Kalman + interpolation")
        m = imputed[f"{sensor}_was_imputed"].iloc[lo:hi].astype(bool)
        ax.scatter(its.iloc[lo:hi][m], imputed.loc[lo:hi-1, f"imputed_{sensor}"][m], color=COLORS["red"], s=20, zorder=4, label="Replaced")
        ax.set_ylabel(sensor.title()); ax.legend(loc="best", fontsize=8)
    axes[0].set_title("Anomaly-Aware Imputation: Before vs After", weight="bold")
    fig.tight_layout()
    path = assets_dir / "imputation_before_after.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig); paths.append(path)

    # Health history.
    fig, ax = plt.subplots(figsize=(14, 5))
    hts = pd.to_datetime(health["timestamp"])
    for sensor, color in zip(["temperature", "pressure", "humidity"], [COLORS["red"], COLORS["cyan"], COLORS["green"]], strict=True):
        ax.plot(hts, health[f"{sensor}_health"], label=sensor.title(), lw=1.3, color=color)
    ax.axhline(70, color=COLORS["amber"], linestyle="--", label="Maintenance threshold")
    ax.set_ylim(0, 102); ax.set_ylabel("Health score (0–100)"); ax.set_title("Rolling Sensor Health & Degradation", weight="bold")
    ax.legend(ncol=4, fontsize=9); fig.tight_layout()
    path = assets_dir / "sensor_health.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig); paths.append(path)

    # SHAP global importance.
    top = shap_importance.head(15).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top["feature"].str.replace("_", " "), top["mean_abs_shap"], color=COLORS["cyan"])
    ax.set_xlabel("Mean |SHAP value|"); ax.set_title("Root-Cause Explainability — Global SHAP Importance", weight="bold")
    fig.tight_layout()
    path = assets_dir / "shap_feature_importance.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig); paths.append(path)
    return paths
