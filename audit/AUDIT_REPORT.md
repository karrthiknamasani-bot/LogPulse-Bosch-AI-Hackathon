# LogPulse — Complete Technical Integrity, Data Validation & UI Audit Report

## 1. Executive Summary
An independent end-to-end audit was executed directly against the raw OpenStack datasets (`kalaki` and `loghub`), `outputs/structured_logs.parquet`, `models/feature_engineering.py`, saved `.pkl` models (`kalaki_hybrid_engine.pkl`, `loghub_timewindow_engine.pkl`), `agents/realtime_log_agent.py`, and the live Streamlit UI (`http://localhost:8502`).

- **All 10 audit artifacts** were generated programmatically in `milestone1/LogPulse/audit/`.
- **Zero fabricated metrics, zero label leakage, and zero VM ID overlap** across train/val/test partitions were confirmed.

---

## 2. Data Source & Parsing Integrity (`DATA_VALIDATION.json`)
| Metric | Reference Value | Independently Verified | Source Artifact / Function | Status |
|---|---:|---:|---|---|
| Raw files | 7 | **7** | `audit_data_and_parsing()` | PASS |
| Raw lines | 372,685 | **372,685** | `audit_data_and_parsing()` | PASS |
| Blank lines | 1,415 | **1,415** | `audit_data_and_parsing()` | PASS |
| Non-record lines (30,860 continuations + 2,130 malformed) | 32,990 | **32,990** | `audit_data_and_parsing()` | PASS |
| Parsed structured records | 338,280 | **338,280** (`130,468` Kalaki + `207,812` LogHub) | `structured_logs.parquet` | PASS |
| Exact duplicate records | 11,768 | **11,768** (preserved) | `audit_data_and_parsing()` | PASS |
| Template matching coverage (`E1–E92`) | 95.4% | **95.37%** (`322,626` matched; `15,654` `E0` unmatched) | `structured_logs.parquet` | PASS |
| VM sequences | 7,665 | **7,665** (`6,816` Normal / `849` Abnormal, `7,665` unique IDs) | `sequences.csv` | PASS |
| Random sample audit (`seed=42`, 21 lines) | — | **21 / 21** matched raw source lines | `DATA_VALIDATION.json` | PASS |

---

## 3. Feature, Split & Leakage Audit (`FEATURE_SCHEMA.json`, `SPLIT_AUDIT.json`, `LEAKAGE_CHECK_REPORT.md`)
- **Features:** `25` core numerical features + normal-training-vocabulary template counts (`FeatureExtractor` in `models/feature_engineering.py`), identical for training and live inference.
- **Label / Filename Leakage:** `0` label, scenario, or filename proxies used.
- **Kalaki Split (`60/20/20` normal + all anomaly in test):** `train_normal=2,967`, `val_normal=989`, `test_normal=989`, `test_anomaly=651`. `vm_id_overlap_train_test = 0`, `vm_id_overlap_train_val = 0`.
  - *Note:* `934 / 989` normal test sequences have an identical event-ID sequence in normal training (expected for deterministic healthy VM workflows); `0 / 651` abnormal test sequences match any normal training sequence.
- **LogHub Split (`60/20/20` chronological normal + abnormal in test):**
  - 5-min windows: `train_normal=196`, `val_normal=65`, `test_normal=67`, `test_anomaly=29`.
  - VM sequences: `195 / 198` abnormal AIT sequences are identical to normal sequences (confirmed limitation; not hidden).

---

## 4. Model Evaluation Audit (`MODEL_EVALUATION.json`, `TEST_PREDICTIONS.csv`)
Executed directly from saved `.pkl` models (`n_estimators=200`, `seed=42`, `if_quantile=0.01`, `mad_z=4.0`, `len_z=3.5`, `freq_z=4.0`):
- **Kalaki (`kalaki_vm_sequences`):** `TP=651`, `FP=6`, `FN=0`, `TN=983` | **Precision=0.9909**, **Recall=1.0000**, **F1=0.9954**, **PR-AUC=1.0000**, **FPR=0.0061** (`0.61%`).
- **LogHub (`loghub_5min_windows`):** `TP=7`, `FP=67`, `FN=22`, `TN=0` | **Precision=0.0946**, **Recall=0.2414**, **F1=0.1359**, **PR-AUC=0.1769**, **FPR=1.0000**.

---

## 5. Real-Time Replay & Agent Audit (`REPLAY_VALIDATION.json`)
- **Kalaki `dhcp_off` incremental replay:** `4,195 / 4,195` records processed, `231` alerts emitted (`20` duplicates suppressed), `min_first_flagged_event_pos = 2`, `median_first_flagged_event_pos = 17.0`, `100%` of alerts include raw log evidence & source references, `100%` deterministic explanations when `GEMINI_API_KEY` is unset.
- **LogHub `injected_failure` replay:** Real `2017-...` timestamps preserved.
