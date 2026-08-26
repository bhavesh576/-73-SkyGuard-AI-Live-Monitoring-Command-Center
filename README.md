# SkyGuard AI

**Intelligent Real-Time Anomaly Detection for Automatic Weather Station (AWS) sensors**  
Smart India Hackathon prototype · Ministry of Earth Sciences / India Meteorological Department
https://bhavesh576-skyguard-ai-live-monitoring-command-cente-app-ncxs6x.streamlit.app/

SkyGuard AI accepts exactly three measured inputs—**temperature (°C), atmospheric pressure (hPa), and relative humidity (%)**—and turns them into a 0–100 anomaly score, fault class, SHAP explanation, corrected value, and predictive-maintenance signal.


## Project Preview

Here are some screenshots showcasing the SkyGuard AI platform and its major modules.

<table>
  <tr>
    <td align="center">
      <img src="img1.png" width="100%">
      <br>
      <b>Live Monitoring Command Center</b>
    </td>
    <td align="center">
      <img src="img2.png" width="100%">
      <br>
      <b>Anomaly Investigation</b>
    </td>
    <td align="center">
      <img src="img3.png" width="100%">
      <br>
      <b>Sensor Health</b>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="img4.png" width="100%">
      <br>
      <b>Model Performance</b>
    </td>
    <td align="center">
      <img src="img5.png" width="100%">
      <br>
      <b>Model Ablation & Ensemble Analysis</b>
    </td>
    <td align="center">
      <img src="img6.png" width="100%">
      <br>
      <b>Edge Deployment</b>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="img7.png" width="100%">
      <br>
      <b>Root Cause Classification</b>
    </td>
    <td align="center">
      <img src="img8.png" width="100%">
      <br>
      <b>Explainable AI & SHAP Analysis</b>
    </td>
    <td></td>
  </tr>
</table>



> **Executed prototype, not a mock-up:** the repository includes the generated 8,760-row dataset, fitted models, ONNX/INT8 exports, all predictions, plots, a static report, and the run log from seed 42.

## Executed results

The final 30% of the year was kept untouched for detection evaluation. Unsupervised layers saw only normal rows in the first 55%; the next 15% was used to set one operating threshold. Because AWS quality control is safety-sensitive, the threshold maximizes validation F1 subject to at least 99% validation recall.

| Metric | Locked test result |
|---|---:|
| Rows / anomalous rows | 2,628 / 716 |
| **Precision** | **0.9304** |
| **Recall** | **0.9148** |
| **F1** | **0.9225** |
| **ROC-AUC** | **0.9736** |
| **PR-AUC** | **0.9393** |
| Accuracy | 0.9581 |
| False-alarm rate | 2.56% |
| Confusion matrix `[[TN,FP],[FN,TP]]` | `[[1863,49],[61,655]]` |
| Selected anomaly threshold | 24.0 / 100 |

The Random Forest root-cause classifier scored **99.76% held-out accuracy** and **0.9982 macro-F1** on a stratified 414-row fault test set. That evaluation model is tested before the deployable classifier is refit on all labelled synthetic fault examples.

Layer test ROC-AUC demonstrates complementary behavior:

| Layer | ROC-AUC |
|---|---:|
| Physics / rules | 0.6842 |
| Statistical | 0.8921 |
| Isolation Forest + One-Class SVM | 0.9245 |
| LSTM autoencoder | 0.9335 |
| **Weighted hybrid ensemble** | **0.9736** |

All numbers above are read from [`results/metrics.json`](results/metrics.json), not invented dashboard constants. Re-run with the same seed to reproduce them.

## Architecture

```text
Temperature ─┐
Pressure ────┼─> causal feature engineering ─┬─> L1 physics / rules (30%) ─────┐
Humidity ────┘   rolling 3/6/24h, derivatives ├─> L2 Z + IQR + rolling MAD (22%)│
                    dew point, correlations   ├─> L3 IF + One-Class SVM (23%) ──┼─> weighted vote
                    harmonic time encoding    └─> L4 LSTM autoencoder (25%) ────┘   + consensus
                                                                                       │
                      ┌────────────────────────────────────────────────────────────────┤
                      ▼                         ▼                    ▼                   ▼
              0–100 severity score     Random Forest cause    Kalman repair      health / ETA
                                                │
                                         SHAP TreeExplainer
                                                │
                                      operator-readable sentence
```

Hard safety interlocks impose a minimum score for missing telemetry, impossible hot/saturated combinations, extreme temperature spikes, and a confirmed frozen run. They prevent weighted averaging from hiding a critical deterministic fault. A current-sample relevance gate prevents a 24-hour sequence model from generating long alert tails after a sensor has recovered.

## Modules implemented

### 1. Synthetic AWS data

`skyguard/data_generator.py` creates exactly 8,760 hourly Pune-like records for 2025 with:

- a pre-monsoon temperature peak and 15:00 diurnal maximum;
- inverse daily temperature/RH coupling;
- June–September monsoon RH elevation and smooth rain/synoptic events;
- station pressure based on the ISA formula at 560 m altitude;
- AR(1) weather noise rather than independent white noise;
- non-overlapping ground-truth **SPIKE, FROZEN_SENSOR, DRIFT, COMM_ERROR, PHYSICS_VIOLATION, and NOISE** faults.

Output schema is exactly:

```text
timestamp, temperature, pressure, humidity, is_anomaly, anomaly_type
```

Final class counts: NORMAL 7,230; DRIFT 873; FROZEN_SENSOR 248; NOISE 215; COMM_ERROR 114; PHYSICS_VIOLATION 59; SPIKE 21.

### 2–3. Four-layer detector and feature engineering

- **Physics:** Magnus dew point, psychrometric hot/RH check, altitude-adjusted pressure, rate limits, range checks, missing packets and unchanged-run logic.
- **Statistics:** global Z-score, Tukey outer IQR fences, causal rolling MAD, variance bursts and a train-only harmonic climatology residual.
- **ML:** robust scaling, 180-tree Isolation Forest and RBF One-Class SVM. Seasonal raw levels are excluded so an unseen winter is not automatically called a fault.
- **Deep learning:** real PyTorch sequence-to-sequence LSTM autoencoder, 24-hour windows, seven derived channels, trained only on contiguous normal windows.
- **Features:** 3/6/24-hour means, medians, standard deviations and MAD; 1-hour derivative; 24/168-hour slopes; dew point/depression; rolling correlation drift; daily, semi-daily, annual and semi-annual encodings.

The final score is a bounded weighted vote (30/22/23/25), with a small independent-agreement bonus and auditable safety floors.

### 4–5. Root cause and explainability

A class-balanced Random Forest maps alerts to the six fault classes. `shap.TreeExplainer` is run for every emitted alert. `results/anomaly_table.csv` includes the top SHAP driver and a complete sentence, for example:

> Anomaly detected: temperature 53.9°C is 6.5 robust standard deviations from its 24-hour rolling median. Root cause: SPIKE (95.4% confidence); SHAP's strongest decision driver was temperature residual 24-hour.

### 6. Sensor health and maintenance

Each sensor receives a causal 0–100 score from recent missingness, frozen runs, robust residuals, variance and ensemble burden. Linear regression over the latest 30 days models the smoothed absolute climatology error residual; its slope projects when a robust residual-maintenance threshold will be crossed. A health-score trend is retained for context. Stable sensors return “no degradation” instead of a fabricated date.

### 7. Imputation

Only implicated readings are replaced. A bidirectional constant-velocity Kalman smoother is blended with linear interpolation; trusted observations remain untouched. See `results/imputed_data.csv` and `assets/imputation_before_after.png`.

### 8. Streamlit command centre

Six complete interactive pages are in `app.py` (the dashboard only reads saved artifacts and never retrains models):

1. **Live Monitor** — responsive 0.5-second replay fragment, six live KPIs, 72-hour sliding Plotly streams, speed/date controls, toast alerts and a terminal-style feed;
2. **Time Series Explorer** — zoom/pan/range slider, date/type filters, raw/detrended/residual modes, ground truth, threshold windows and corrected-value overlays;
3. **Anomaly Investigation** — sortable/filterable selectable table, local SHAP waterfall, before/after imputation, simulated neighboring-station context, acknowledgement/dismissal workflow and CSV export;
4. **Sensor Health** — three gauges, 30-day trends, maintenance confidence, degradation rates, predictive Gantt timeline and session-persistent scheduling log;
5. **Model Performance** — four analytics tabs covering binary metrics, ROC/PR, layer ablation and toggles, root-cause diagnostics, SHAP beeswarm and score distributions;
6. **Edge Deployment** — two-tier architecture, measured FP32/INT8 artifact comparison, ESP32 RAM/flash/power budgeting, battery calculator and readiness checklist.

### 9. Edge AI

The 2,347-parameter LSTM is exported to ONNX opset 17 and dynamically quantized to INT8.

| Evidence from this run | Result |
|---|---:|
| FP32 ONNX | 14.21 KB |
| INT8 ONNX | 11.63 KB |
| Measured ONNX Runtime latency | 0.0483 ms/inference |
| Measured PyTorch FP32 latency | 0.2971 ms/inference |
| Estimated MACs | 51,552 |
| Estimated ESP32-S3 latency | ~6.444 ms |
| Estimated active draw | ~264 mW (80 mA × 3.3 V) |
| Estimated energy/inference | ~1.701 mJ |

Desktop latency and file sizes are measured by the executed code. ESP32 values are deliberately labelled engineering estimates pending board tests. The MCU tier keeps physics checks, streaming features, a 168-byte INT8 ring buffer, and the compact LSTM; the ~1 MB root-cause forest, IF/SVM and SHAP stay at the gateway/cloud. See [`edge/README.md`](edge/README.md).

## Quick start

### Local

```bash
cd SkyGuard-AI
python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run_pipeline.py                # ~22 seconds on the reference CPU
streamlit run app.py
```

Open `http://localhost:8501`. To use already-generated evidence, skip `run_pipeline.py`.

### Make

```bash
make install
make pipeline
make test
make dashboard
```

### Docker

```bash
docker compose up --build
```

The image includes a Streamlit health check at `/_stcore/health` and runs as a single reproducible dashboard service.

## Project layout

```text
SkyGuard-AI/
├── app.py                         # six-page Streamlit command centre
├── run_pipeline.py                # one-command full experiment
├── skyguard/
│   ├── config.py                  # station and model configuration
│   ├── data_generator.py          # 8,760 rows + six ground-truth fault types
│   ├── features.py                # causal features + harmonic climatology
│   ├── detectors.py               # physics, statistics, IF + OCSVM
│   ├── lstm_autoencoder.py        # PyTorch sequence autoencoder
│   ├── root_cause.py              # Random Forest fault classifier
│   ├── explainability.py          # SHAP + operator narratives
│   ├── health.py                  # health score and maintenance regression
│   ├── imputation.py              # Kalman/interpolation correction
│   ├── edge.py                    # ONNX, INT8 and latency benchmark
│   ├── visualization.py           # seven publication-ready plots
│   └── pipeline.py                # orchestration, evaluation and report
├── data/                          # raw CSV + engineered Parquet
├── models/                        # fitted sklearn and LSTM artifacts
├── edge/                          # ONNX/TorchScript exports + benchmark JSON
├── results/                       # predictions, alerts, SHAP, metrics, report
├── assets/                        # generated PNG visualizations
├── tests/                         # deterministic unit/integration checks
├── requirements.txt
├── Dockerfile / docker-compose.yml
└── Makefile
```

## Reproducibility and metric integrity

- One seed (`42`) controls NumPy, sklearn and PyTorch.
- All rolling features are causal (`shift(1)` before rolling baselines).
- Detection models fit only on labelled-normal rows before the train boundary.
- Threshold selection sees validation labels but never test labels.
- Test metrics are row-wise, not inflated with “point-adjusted” event scoring.
- SHAP is applied to the actual deployed Random Forest.
- Synthetic results demonstrate system function; field deployment still requires IMD station data, site-specific climatology calibration and hardware validation.

## Visualization artifacts

- `results/skyguard_report.html` — self-contained executed-results report;
- `assets/timeseries_anomalies.png`;
- `assets/model_performance.png`;
- `assets/layer_score_distributions.png`;
- `assets/root_cause_confusion_matrix.png`;
- `assets/imputation_before_after.png`;
- `assets/sensor_health.png`;
- `assets/shap_feature_importance.png`.

## SIH judging alignment

| Criterion | Evidence |
|---|---|
| Innovation (25%) | Physics + robust statistics + two classical novelty models + LSTM, consensus logic, root cause, repair and maintenance in one traceable pipeline |
| Detection accuracy (20%) | Locked-test F1 0.9225, ROC-AUC 0.9736, PR-AUC 0.9393 |
| Real time (15%) | Causal features, batched training, 0.0483 ms measured ONNX inference, live simulator |
| Explainability (10%) | Rule trace + per-alert SHAP narrative + global SHAP plot |
| Scalability (10%) | Stateless hourly features, joblib models, gateway/device split, Docker |
| Deployability (10%) | One-command pipeline, pinned dependencies, health check, ONNX/INT8 artifacts |
| Visualization (5%) | Six dashboard pages plus seven generated plots and static report |
| Energy efficiency (5%) | 2,347 parameters, 51.6K MACs, hourly duty-cycle estimate with honest assumptions |

## Important field-deployment note

This is a production-structured **prototype**, not an IMD-certified quality-control product. Synthetic labels make controlled evaluation possible but do not replace validation on calibrated AWS stations across India's climatic zones. Before operational use: retrain the climatology per site, conduct blocked multi-station validation, sign model artifacts, add MQTT/Kafka ingestion and observability, and benchmark the exact TFLite Micro/ESP-DL build on target hardware.
