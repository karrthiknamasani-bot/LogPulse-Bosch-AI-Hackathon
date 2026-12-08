# LogPulse — Milestone 1: Google Colab Guide, Validation & 3-Minute Presentation

## 1. Google Colab Execution Instructions
1. Open [Google Colab](https://colab.research.google.com/) and upload `colab/LogPulse_Milestone_1_OpenStack_clean.ipynb` (or the executed `LogPulse_Milestone_1_OpenStack.ipynb`).
2. Keep the default **CPU runtime** (`Runtime -> Change runtime type -> CPU`; no GPU or API keys required).
3. In **Section 3 (Dataset Loading)**, choose one of two methods:
   - **Option A (`LOAD_METHOD = "zip_upload"`):** Run the cell and upload `colab/LogPulse_OpenStack_Dataset.zip` when prompted.
   - **Option B (`LOAD_METHOD = "drive"`):** Upload the `raw/` folder (from `LogPulse_OpenStack_Dataset.zip`) to Google Drive at `/MyDrive/LogPulse_Data/raw`, then run the cell to mount Drive.
4. Click **Runtime -> Run all** to execute all 12 sections end-to-end.

> **Limitation Note:** Direct execution inside Google Colab cloud servers was not triggered from this local environment; the notebook was executed end-to-end locally via `jupyter nbconvert --execute` using CPU-only libraries (`pandas`, `numpy`, `matplotlib`, `plotly`, `pyarrow`) and standard `google.colab` guarded hooks.

---

## 2. Validation & Reconciliation Report (Notebook vs. Existing Pipeline)

| Metric | Existing Pipeline / Dashboard | Executed Colab Notebook | Match |
|---|---:|---:|---|
| Datasets | 2 (`kalaki`, `loghub`) | 2 (`kalaki`, `loghub`) | Exact |
| Raw files | 7 | 7 | Exact |
| Total raw lines | 372,685 | 372,685 | Exact |
| Parsed structured records | 338,280 | 338,280 | Exact |
| Kalaki records | 130,468 | 130,468 | Exact |
| LogHub records | 207,812 | 207,812 | Exact |
| Template matching coverage | 95.4% | 95.4% | Exact |
| VM sequences | 7,665 | 7,665 | Exact |
| Normal sequences | 6,816 | 6,816 | Exact |
| Abnormal sequences | 849 | 849 | Exact |
| Kalaki abnormal-only templates | 28 | 28 | Exact |
| Kalaki error rate (Anomaly vs. Normal) | 381.23 vs. 3.17 / 1k (~120.3x) | 381.23 vs. 3.17 / 1k (~120.3x) | Exact |
| LogHub `nova-api` requests | 98,733 | 98,733 | Exact |
| LogHub API median / P95 latency | 259.6 ms / 381.8 ms | 259.58 ms / 381.82 ms | Exact |
| AIT LogHub identical abnormal sequences | 195 / 198 | 195 / 198 | Exact |

---

## 3. Three-Minute Evaluator Presentation Script (Milestone 1 Only)

- **0:00 – 0:35 | Problem & Objective:**
  "Cloud infrastructure teams spend hours manually searching OpenStack logs after a VM fails. In Milestone 1 of **LogPulse**, our goal is to ingest raw historical logs, structure them with standard event templates, and discover baseline operational behaviour before building any predictive models."
- **0:35 – 1:20 | Stage 1 — Ingest & Explore:**
  "We combined two OpenStack benchmarks: **Kalaki** (normal VM creation plus 3 real failure scenarios: DHCP off, VM undefined, VM destroyed) and **LogHub** (multi-day timestamped telemetry). Across 7 files and 372,685 raw lines, we account for every blank line and multi-line Python traceback, yielding 338,280 valid log records—with zero fabricated timestamps or host CPU/memory metrics."
- **1:20 – 2:05 | Stage 2 — Parse & Structure:**
  "Using our unified parser and the 92 AIT OpenStack event templates, we extract timestamps, components, request IDs, VM instance UUIDs, and API latencies, achieving **95.4% template coverage** and grouping records into **7,665 VM lifecycle sequences**."
- **2:05 – 3:00 | Stage 3 — Key Events, Metrics & Behavioural Patterns:**
  "Three clear patterns emerged: (1) Abnormal Kalaki runs emit **120x more errors** (381.2 vs. 3.2 per 1,000 records) and trigger **28 failure-exclusive event templates**; (2) LogHub `nova-api` telemetry gives us a baseline of **98,733 requests** at **259.6 ms median** and **381.8 ms P95** latency; and (3) **195 of 198** LogHub abnormal sequences are identical to normal ones, proving why Kalaki must be our Milestone 2 evaluation benchmark while LogHub anchors temporal and latency analysis."
