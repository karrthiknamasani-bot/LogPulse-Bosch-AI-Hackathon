# LogPulse — Day 1 Technical Handover (for Day 2)

**Project:** LogPulse — Predictive Incident Intelligence (Bosch AI Hackathon)  
**Scope Completed:** Milestone 1 (Setup & Exploration) + Phase 2 (Hybrid Anomaly Engine) + Phase 3 (Historical Log Replay Agent) + Phase 4 (Observability Console)

---

## 1. Verified Day 1 Baseline
- **Raw Accounting:** `7` files, `372,685` raw lines -> `1,415` blank, `30,860` continuation/traceback, `2,130` malformed, `338,280` parsed records (`130,468` Kalaki + `207,812` LogHub).
- **Template Coverage:** `95.37%` (`322,626` matched to `E1–E92`; `15,654` unmatched `E0`).
- **VM Sequences:** `7,665` unique `seq_id`s (`6,816` Normal / `849` Abnormal).
- **Model Performance (Held-Out Test):**
  - **Kalaki (`kalaki_vm_sequences`):** `P=0.9909`, `R=1.0000`, `F1=0.9954`, `PR-AUC=1.0000`, `FPR=0.0061` (`TP=651, FP=6, FN=0, TN=983`).
  - **LogHub (`loghub_5min_windows`):** `P=0.0946`, `R=0.2414`, `F1=0.1359`, `PR-AUC=0.1769`, `FPR=1.0000` (due to `195/198` identical abnormal AIT sequences and cross-run drift).

---

## 2. Stable Handover Artifacts & Interfaces
All schemas are documented in `DATA_CONTRACT.md` and `audit/FEATURE_SCHEMA.json`:
- `utils/data_interface.py`: PyArrow-backed query layer (`load_structured_logs`, `query_logs`, `get_vm_sequences`, `get_vm_logs`, `get_api_latency_metrics`, `validate_phase1_foundation`).
- `outputs/structured_logs.parquet`: `338,280` records (`source_file`, `line_no`, `instance_id`, `request_id`, `event_id`, `content` preserved).
- `outputs/sequences.csv`: `7,665` VM sequences (`events`, `length`, `n_error`, `n_warning`, `spawn_seconds`, `build_seconds`).
- `outputs/realtime_alerts.json` & `outputs/realtime_alerts.csv`: Deduplicated alerts with `alert_id`, `instance_id`, `request_id`, `first_flagged_event_pos`, `observed_value`, `normal_baseline`, `supporting_raw_logs`, and `source_references`.
- `outputs/models/kalaki_hybrid_engine.pkl` & `outputs/models/loghub_timewindow_engine.pkl`: Frozen `HybridAnomalyDetector` + `FeatureExtractor` pipelines.

---

## 3. Day 2 Scope (Next Steps)
1. **Incident Correlation Agent:** Group related alerts across `request_id`, `instance_id`, and time windows (`loghub`).
2. **Failure Prediction Agent:** Train early-prefix failure predictors on Kalaki VM sequences (distinguishing failure probability from Day 1's `0–100` anomaly deviation score).
3. **AI Remediation Advisor:** Grounded RAG / LLM recommendations using verified Day 1 evidence and OpenStack runbooks.

---

## 4. Known Limitations Preserved Honestly
- No CPU, memory, or host metrics exist in the OpenStack logs.
- Kalaki logs contain no timestamps; LogHub's `openstack_abnormal.log` has `195/198` sequences identical to normal ones.
- Real-time monitoring is an offline **Historical Log Replay**, not a live production OpenStack connection.
