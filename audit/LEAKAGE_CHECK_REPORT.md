# LogPulse — Data Leakage & Feature Audit Report

## 1. Feature Leakage Check
- **Core features audited:** 25 (+ normal-vocabulary template counts)
- **Label / Scenario / Filename proxies:** **0** used in `FeatureExtractor` (`models/feature_engineering.py`).
- **Abnormal-only template leakage check:** Abnormal-only templates (28 in Kalaki) were discovered in Milestone 1 EDA (`analysis_agent.py`), NEVER used to build rules. In Phase 2, `unseen_event` only checks whether an event ID is absent from the **normal training vocabulary** (`train_normal=2,967`).

## 2. Partition & Overlap Audit (Kalaki)
- **VM ID overlap (`train` vs `test`):** `0`
- **VM ID overlap (`train` vs `val`):** `0`
- **Exact event-sequence duplicates (`test_normal` also seen in `train`):** `934 / 989` (expected: healthy VMs follow identical normal workflows!)
- **Exact event-sequence duplicates (`test_anomaly` also seen in `train`):** `0 / 651`

## 3. LogHub Limitation Confirmed
- **AIT LogHub abnormal sequences identical to normal:** `195 / 198`