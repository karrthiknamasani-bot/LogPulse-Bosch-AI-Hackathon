# 3-minute demo script

**0:00 – Problem (20 s).** Engineers read OpenStack logs after a VM fails. LogPulse learns what a normal VM lifecycle looks like and flags abnormal ones automatically, with evidence.

**0:20 – Data (30 s).** Dashboard section 2. We inspected both public OpenStack versions. LogHub has timestamps, but we measured that 195 of its 198 abnormal sequences are identical to normal ones. So we evaluate on the improved Kalaki version: 3 real failure scenarios, about 130k records.

**0:50 – Parsing (30 s).** Section 3. 132k records are parsed against the 92 AIT templates (88% match), and lines are grouped per VM instance. Our sequences reproduce AIT's counts exactly: 4,945 normal and 651 abnormal.

**1:20 – Key events (30 s).** Section 4. The error rate is 3 per 1,000 records in normal runs vs 381 per 1,000 in failures. 28 event types appear only in failures. Abnormal sequences are about twice as long.

**1:50 – Detection (40 s).** Sections 5 and 6. Five explainable detectors are trained only on normal runs. Held-out result: F1 0.97, recall 100%, false-positive rate 0.9%. Open one High anomaly and show its reasons plus the real log lines, e.g. VirtualInterfaceCreateException.

**2:30 – Day 2 (30 s).** anomalies.csv and sequences.csv feed the Correlation, Prediction and Advisor agents tomorrow.

# Checklist
- [ ] `python main.py` runs without errors
- [ ] Dashboard opens; all 7 sections load
- [ ] reports/milestone1_report.md exists
- [ ] Screenshots taken as a backup

# Likely judge questions
1. **Why not use the labels to train?** The detector is trained only on normal runs. Labels are used only to measure precision and recall, so it can flag failure types it has never seen.
2. **Is F1 0.97 real?** Yes. It's measured on 3,956 normal and 651 abnormal sequences the model never saw. With AIT's tiny 1% training split, F1 is 0.79 because rare-but-normal events cause false positives. We report both.
3. **Why does LogHub score so low?** 98.5% of its abnormal sequences are identical to normal ones, which caps any sequence method at 1.5% recall. This matches the AIT critical review. It's a property of the dataset.
4. **Where are CPU and memory metrics?** They aren't in these logs, and we didn't invent them. We use only what nova logs itself: API latency, status codes, spawn and build durations.
5. **How does this become predictive tomorrow?** Correlate events across services and instances, learn which early events in a sequence come before a failure (prefix prediction), and add an Advisor agent that explains with evidence.
