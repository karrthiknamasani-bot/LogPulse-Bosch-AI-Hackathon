# LogPulse — Predictive Incident Intelligence

**Bosch AI Hackathon | Day 1 Complete Implementation (Milestone 1 & Milestone 2)**

LogPulse transforms raw OpenStack infrastructure logs into structured operational telemetry, extracts leak-free numerical features, runs a hybrid anomaly detection engine trained strictly on normal behaviour, and streams historical logs through an enterprise monochrome observability console.

---

## Architecture (4 Phases)

1. **Phase 01 · Data Intelligence (`Milestone 1`):**
   - Ingests **Kalaki OpenStack** (normal + 3 failure scenarios) and **LogHub OpenStack** (timestamped multi-day logs) using the **92 AIT OpenStack event templates**.
   - Accounts for every raw line (blank, continuation/traceback, malformed, parsed) and stores structured telemetry in CSV and PyArrow Parquet (`utils/data_interface.py`).
2. **Phase 02 · Feature & Model Engine (`Milestone 2`):**
   - `models/feature_engineering.py` (`FeatureExtractor`): Extracts **25 core numerical features** across 7 categories (Severity, Frequency, Temporal, Performance, Sequential, Component, VM Lifecycle) + normal-training-vocabulary template counts.
   - `models/hybrid_anomaly_engine.py` (`HybridAnomalyDetector`): Combines **Isolation Forest** (`n_estimators=200`), **Robust MAD / Z-score**, **Unseen Event Templates**, **Unseen Transitions**, and **Frequency/Length Deviations** trained strictly on normal data (`60/20/20` train/val/test).
3. **Phase 03 · Real-Time Log Analysis Agent:**
   - `agents/realtime_log_agent.py`: Bounded-memory **Historical Log Replay** performing incremental inference on observed records only, with alert deduplication, raw log evidence, source line references, and deterministic explanations (plus optional `GEMINI_API_KEY` enrichment).
4. **Phase 04 · Observability Console (`app.py`):**
   - Monochrome black (`#090909`) Streamlit + Plotly dashboard with 8 modules: `Command Center`, `Dataset Explorer`, `Structured Logs`, `Events & Metrics`, `Feature Explorer`, `Detection Engine`, `Live Monitoring`, `Log Analysis Agent`, and `Findings & Insights`.

---

## Datasets Used (Never Mixed in Train/Test)

| Dataset | Source | Records | VM Sequences | Strengths & Limitations |
|---|---|---:|---:|---|
| **Kalaki et al.** | [ParisaKalaki/openstack-logs](https://github.com/ParisaKalaki/openstack-logs) | `130,468` | `5,596` (`4,945` Normal / `651` Anomaly) | 3 separable failure scenarios (`dhcp_off`, `undefine_vm_after_create`, `destroy_vm_immediately_after_create`); **no timestamps**. |
| **LogHub (Du et al.)** | [logpai/loghub](https://github.com/logpai/loghub) / [Zenodo 3227177](https://zenodo.org/records/3227177) | `207,812` | `2,069` (`1,871` Normal / `198` Anomaly) | Real timestamps & `98,733` `nova-api` latencies (`259.58 ms` median, `381.82 ms` P95); **195/198** abnormal AIT sequences match normal ones. |
| **AIT Templates** | [ait-aecid/anomaly-detection-log-datasets](https://github.com/ait-aecid/anomaly-detection-log-datasets) | — | — | Shared 92 OpenStack event templates (`95.37%` overall match coverage). |

---

## Verified Model Results (Held-Out Test Data, CPU)

| Benchmark | Detector | Precision | Recall | F1 | PR-AUC | FPR | Confusion Matrix (TP/FP/FN/TN) |
|---|---|---:|---:|---:|---:|---:|---|
| `kalaki_vm_sequences` | **hybrid (Selected)** | **0.9909** | **1.0000** | **0.9954** | **1.0000** | **0.0061** | `651 / 6 / 0 / 983` |
| `kalaki_vm_sequences` | `unseen_transition` | 0.9909 | 1.0000 | 0.9954 | 0.9999 | 0.0061 | `651 / 6 / 0 / 983` |
| `kalaki_vm_sequences` | `unseen_event` | 0.9984 | 0.9877 | 0.9931 | 0.9918 | 0.0010 | `643 / 1 / 8 / 988` |
| `kalaki_vm_sequences` | `rolling_mad` | 0.9911 | 0.6805 | 0.8069 | 0.9863 | 0.0040 | `443 / 4 / 208 / 985` |
| `kalaki_vm_sequences` | `isolation_forest` | 0.9452 | 0.2120 | 0.3463 | 0.8718 | 0.0081 | `138 / 8 / 513 / 981` |
| `loghub_5min_windows` | `hybrid` | 0.0946 | 0.2414 | 0.1359 | 0.1769 | 1.0000 | `7 / 67 / 22 / 0` |

> **Note:** `anomaly_score` (`0–100`) is a deviation index relative to the normal baseline—**not** a failure probability.

---

## Setup & Reproduction (Excluded Datasets & Models)

Raw datasets, Parquet files, and `.pkl` models are excluded from Git via `.gitignore`. To reproduce everything locally:

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Download public datasets into data/raw/
mkdir -p data/raw && cd data/raw
git clone --depth 1 https://github.com/ParisaKalaki/openstack-logs.git
git clone --depth 1 https://github.com/ait-aecid/anomaly-detection-log-datasets.git
git clone --depth 1 https://github.com/logpai/loghub.git
# Optional full LogHub logs (Zenodo 3227177 OpenStack.tar.gz) -> extract to data/raw/OpenStack/
cd ../..

# 3. Run Milestone 1 pipeline, Phase 2 training, Phase 3 replay & full audit
python main.py
python -m agents.phase2_anomaly_runner
python -m agents.realtime_log_agent
python -m audit.run_full_audit

# 4. Launch the Observability Dashboard
streamlit run app.py
```

---

## Key Project Files
- `app.py` — 8-module monochrome black Observability Console
- `main.py` — Milestone 1 pipeline entry point
- `models/feature_engineering.py` — 27-feature leak-free `FeatureExtractor`
- `models/hybrid_anomaly_engine.py` — 5-detector `HybridAnomalyDetector`
- `agents/phase2_anomaly_runner.py` — Separate Kalaki & LogHub training/validation/evaluation
- `agents/realtime_log_agent.py` — Historical Log Replay & alert generation
- `utils/data_interface.py` — Cached PyArrow Parquet query layer (`DATA_CONTRACT.md`)
- `colab_fixed/LogPulse_Milestone_1_OpenStack_FIXED.ipynb` — Self-contained Google Colab Milestone 1 notebook
- `docs/LogPulse_Day1_Handover.md` — Day 1 to Day 2 technical handover
- `audit/` — Independent verification reports (`AUDIT_REPORT.md`, `DATA_VALIDATION.json`, `SPLIT_AUDIT.json`, `MODEL_EVALUATION.json`, etc.)
