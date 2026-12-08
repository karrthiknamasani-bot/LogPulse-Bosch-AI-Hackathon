# LogPulse — Phase 1 Data Contract (for Phase 2 & Phase 4)

## 1. Purpose
This document defines the stable data files, schemas, dataset-separation rules, and Python query interface (`utils/data_interface.py`) produced by **Phase 1 (Data Intelligence)** for **Phase 2 (Anomaly Engine)** and **Phase 4 (Website / Dashboard)**.

---

## 2. Dataset Separation Rules (Mandatory)
1. **Never mix `kalaki` and `loghub` in one train/test split.**
2. **Respect `DATASET_CAPABILITIES`:**
   - `kalaki` (`130,468` records, `5,596` sequences): **no timestamps**, **no PID**, **no service**, **no `api_latency_s`**. Has `spawn_seconds` / `build_seconds` and 3 separable failure scenarios (`dhcp_off`, `undefine_vm_after_create`, `destroy_vm_immediately_after_create`).
   - `loghub` (`207,812` records, `2,069` sequences): **has timestamps**, `pid`, `service`, `api_latency_s` (`98,733` requests), `spawn_seconds` / `build_seconds`. **195/198** abnormal AIT sequences are identical to normal sequences, so LogHub is used for temporal/API latency analysis rather than primary anomaly evaluation.
3. **Never fabricate missing values:** Missing timestamps remain `NaT` / `None`. CPU and memory host metrics do not exist in these logs.
4. **Label Leakage Prevention:** `file_label` (`Normal` / `Anomaly`), `scenario`, and `sequences.csv["label"]` are **evaluation-only** fields and must never be passed as model features.

---

## 3. Canonical Storage Artifacts (`milestone1/LogPulse/outputs/`)

| File | Format | Rows | Primary Use |
|---|---|---:|---|
| `structured_logs.parquet` | Parquet (PyArrow) | `338,280` | Fast columnar queries & Log Explorer (18.1 MB, preferred over CSV) |
| `structured_logs.csv` | CSV | `338,280` | Raw archival / compatibility fallback (143.5 MB) |
| `sequences.csv` | CSV | `7,665` | One row per VM `instance_id` (`events` = space-separated AIT template IDs) |
| `event_frequency.csv` | CSV | `111` | Per-dataset template counts, `rare` (`<=5`), `only_in_abnormal` |
| `timeline_loghub.csv` | CSV | `1,772` | 1-minute severity counts (`CRITICAL`, `ERROR`, `INFO`, `WARNING`) for LogHub |
| `dataset_overview.json` | JSON | — | Raw file inventory, field availability, raw samples |
| `parsing_summary.json` | JSON | — | Line accounting (`lines`, `blank`, `malformed`, `continuation`, `parsed`, `template_matched`) |
| `metrics.json` | JSON | — | Per-dataset metrics, `nova-api` latency summary, AIT separability checks |

---

## 4. Key Schemas

### 4.1 `structured_logs.parquet` (24 columns)
- **Provenance & Raw Evidence:** `dataset` (`kalaki` | `loghub`), `line_no` (int64), `source_file` (str), `content` (str, unchanged log message)
- **Evaluation-Only Ground Truth:** `file_label` (`Normal` | `Anomaly` | `""`), `scenario` (str)
- **Identifiers & Correlation:** `instance_id` (VM UUID or `""`), `request_id` (`req-...` or `""`)
- **Log Attributes:** `timestamp` (`datetime64[ns]`, `NaT` for Kalaki), `pid` (str), `service` (str), `level` (`INFO` | `WARNING` | `ERROR` | `CRITICAL`), `component` (str), `is_error` (bool)
- **AIT Template Fields:** `event_id` (`0..92`, `0` = unmatched), `event_template` (str), `params` (str, ` | `-delimited)
- **Measured Performance Fields (nullable floats/ints):** `api_method`, `api_status` (`Int64`), `api_latency_s`, `spawn_seconds`, `build_seconds`, `destroy_seconds`, `deallocate_network_seconds`

### 4.2 `sequences.csv` (13 columns)
`dataset`, `seq_id` (VM `instance_id`), `label` (`Normal` | `Anomaly` | `""`), `scenario`, `events` (space-separated `event_id`s), `length`, `n_error`, `n_warning`, `start_time`, `end_time`, `duration_s`, `spawn_seconds`, `build_seconds`.

---

## 5. Shared Python Interface (`utils/data_interface.py`)

| Function | Purpose | Caching / Optimization |
|---|---|---|
| `load_structured_logs(dataset=None, columns=None, limit=None)` | Load Parquet records | PyArrow column projection + `dataset` filter pushdown |
| `query_logs(dataset=None, level=None, scenario=None, file_label=None, component=None, instance_id=None, request_id=None, event_id=None, search=None, columns=None, limit=1000)` | Filtered log search preserving raw evidence | Column-pruned Parquet read + bounded slice |
| `get_component_summary(dataset=None)` | Component record/error/warning counts | Reads only 4 columns from Parquet |
| `get_event_summary(dataset=None, only_in_abnormal=False, rare_only=False)` | Template frequency table | `@lru_cache` CSV |
| `get_dataset_metrics(dataset)` | Dataset-specific metrics + `DATASET_CAPABILITIES` | `@lru_cache` JSON |
| `get_api_latency_metrics(dataset="loghub")` | Dynamic API latency percentiles (ms) | Reads 2 columns from Parquet |
| `get_vm_sequences(dataset=None, label=None, scenario=None)` | VM lifecycle sequences | `@lru_cache` CSV |
| `get_vm_logs(instance_id, dataset=None)` | Ordered log trace for one VM | Timestamp-sorted (LogHub) or line-sorted (Kalaki) |
| `get_timeline(dataset="loghub")` | 1-min LogHub activity timeline | `@lru_cache` CSV; returns empty DF for Kalaki |
| `validate_phase1_foundation()` | Dynamically verifies all 9 Milestone 1 benchmarks | Computes from actual Parquet/CSV/AIT files |
