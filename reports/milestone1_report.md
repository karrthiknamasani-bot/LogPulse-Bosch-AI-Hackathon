# LogPulse - Milestone 1 technical report

## 1. Data
| Dataset | File | Label | Lines | Log records | Non-record lines | Duplicates |
|---|---|---|---|---|---|---|
| kalaki | openstack-nova-normal-vm-create.log | Normal | 101,093 | 101,092 | 0 | 3,198 |
| kalaki | openstack-nova-dhcpoff.log | Anomaly | 4,195 | 4,195 | 0 | 600 |
| kalaki | openstack-nova-undefine-vm-after-create.log | Anomaly | 45,655 | 16,029 | 28,778 | 7,262 |
| kalaki | openstack-vm-destroy-immediately-after-create.log | Anomaly | 13,922 | 9,152 | 4,204 | 708 |
| loghub | openstack_normal1.log | Normal | 52,312 | 52,311 | 1 | 0 |
| loghub | openstack_normal2.log | Normal | 137,074 | 137,067 | 7 | 0 |
| loghub | openstack_abnormal.log | Anomaly | 18,434 | 18,434 | 0 | 0 |

Not available in these logs (and not invented): CPU usage time series, memory usage time series, host metrics (these are NOT in the OpenStack logs and are not invented)

Labels: Labels are per source file / failure scenario. Sequences = all lines of one VM instance. An instance is anomalous if it comes from an abnormal-scenario file (same convention as AIT openstack_parse.py).

## 2. Parsing
- Records parsed: 338,280; matched to one of the 92 AIT templates: 95.4%
- Records with a VM instance id (used for sequences): 172,413
- Multi-line tracebacks / XML dumps are counted as continuation lines and skipped safely.

## 3. Key events and metrics
### kalaki
- Records: 130,468; levels: {'INFO': 116947, 'ERROR': 11519, 'WARNING': 2002}
- Errors per 1000 records by label: {'Anomaly': 381.23, 'Normal': 3.17}
- Event types seen only in abnormal runs: 28
- Time range: not available (this OpenStack version has no timestamps)
### loghub
- Records: 207,812; levels: {'INFO': 204506, 'WARNING': 3118, 'ERROR': 186, 'CRITICAL': 2}
- Errors per 1000 records by label: {'Anomaly': 0.0, 'Normal': 0.99}
- Event types seen only in abnormal runs: 0
- nova-api: 98733 requests, median latency 0.2596 s, p95 0.3818 s, status codes {'200': 90633, '404': 3969, '202': 2065, '204': 2064, '503': 2}
- Time range: ['2017-05-14 19:39:01.445000', '2017-05-17 12:02:35.320000']

## 4. Sequence validation and dataset quality
- **kalaki**: AIT has 4945 normal / 651 abnormal sequences; 0 abnormal sequences are identical to a normal one -> max recall for any sequence method = 100.0%. Our parser produced: {'Normal': 4945, 'Anomaly': 651}
- **loghub**: AIT has 1871 normal / 198 abnormal sequences; 195 abnormal sequences are identical to a normal one -> max recall for any sequence method = 1.5%. Our parser produced: {'Normal': 1871, 'Anomaly': 198}

## 5. Anomaly detection (measured on held-out data)
All metrics below are measured on held-out test data. Labels are used only for evaluation, never as model input.

| Evaluation | Train normal | Test normal | Test anomaly | Precision | Recall | F1 | Accuracy | FPR |
|---|---|---|---|---|---|---|---|---|
| kalaki_ours | 989 | 3956 | 651 | 0.9476 | 1.0 | 0.9731 | 0.9922 | 0.0091 |
| kalaki_ait | 50 | 4895 | 651 | 0.6497 | 1.0 | 0.7877 | 0.9367 | 0.0717 |
| loghub_ait | 19 | 1852 | 198 | 0.1 | 0.1061 | 0.1029 | 0.8215 | 0.1021 |

Per-method F1:
- kalaki_ours: unseen_event 0.9931, unseen_transition 0.9731, length 0.8047, frequency 0.5453, isolation_forest 0.185
- kalaki_ait: unseen_event 0.9186, unseen_transition 0.7877, length 0.8051, frequency 0.5034, isolation_forest 0.0
- loghub_ait: unseen_event 0.009, unseen_transition 0.1029, length 0.0293, frequency 0.01, isolation_forest 0.1047

Top anomalies with explanation:
- 135b4c61-ade3-416a-8ee7-7e3ac9f38a2a (High, score 100): new event type(s) never seen in normal runs: E66 'Build of instance <*> aborted: Failed to allocate the network(s), not '; E67 '<*> nova.exception.VirtualInterfaceCreateException: Virtual Interface '; E70 'Received unexpected event <*> for instance with vm_state <*> and task_' | 31 unusual step(s), 
- b497d9ae-8aa3-47f5-8a74-15bc01fde5ce (High, score 100): new event type(s) never seen in normal runs: E66 'Build of instance <*> aborted: Failed to allocate the network(s), not '; E67 '<*> nova.exception.VirtualInterfaceCreateException: Virtual Interface '; E70 'Received unexpected event <*> for instance with vm_state <*> and task_' | 33 unusual step(s), 
- d826a544-a3e4-41a9-9434-c726021b25b0 (High, score 100): new event type(s) never seen in normal runs: E66 'Build of instance <*> aborted: Failed to allocate the network(s), not '; E67 '<*> nova.exception.VirtualInterfaceCreateException: Virtual Interface '; E70 'Received unexpected event <*> for instance with vm_state <*> and task_' | 33 unusual step(s), 

## 6. Limitations
- Kalaki logs have no timestamps, so no time-based detection on them; LogHub has timestamps but its public abnormal sequences are almost identical to normal ones.
- Labels are per failure scenario / VM instance, not per line.
- No CPU / memory time series exist in these logs; only nova's own reported durations and API latency.
- Historical, offline analysis: no live integration (out of scope).

## 7. Handover to Day 2
outputs/anomalies.csv (scored sequences + reasons + evidence lines), outputs/sequences.csv, outputs/structured_logs.csv and outputs/metrics.json have stable columns for the Correlation, Prediction and Advisor agents.