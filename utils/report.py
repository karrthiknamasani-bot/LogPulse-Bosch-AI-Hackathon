"""Stage 5: write reports/milestone1_report.md from the real outputs (no hand-typed numbers)."""
import json

from utils.config import OUT, REPORTS, get_logger

log = get_logger("Report")


def _load(name):
    p = OUT / name
    return json.load(open(p)) if p.exists() else {}


def write_report():
    ov, ps, m, a = (_load(n) for n in ("dataset_overview.json", "parsing_summary.json", "metrics.json",
                                       "anomaly_summary.json"))
    L = ["# LogPulse - Milestone 1 technical report", "",
         "## 1. Data", "| Dataset | File | Label | Lines | Log records | Non-record lines | Duplicates |",
         "|---|---|---|---|---|---|---|"]
    for f in ov.get("files", []):
        L.append(f"| {f['dataset']} | {f['file']} | {f['label']} | {f['total_lines']:,} | {f['log_records']:,} | "
                 f"{f['non_record_lines']:,} | {f['exact_duplicate_records']:,} |")
    L += ["", "Not available in these logs (and not invented): " + ", ".join(ov.get("not_available_anywhere", [])),
          "", f"Labels: {ov.get('label_granularity', '')}", "",
          "## 2. Parsing",
          f"- Records parsed: {ps.get('totals', {}).get('parsed', 0):,}; matched to one of the 92 AIT templates: "
          f"{ps.get('template_match_rate', 0):.1%}",
          f"- Records with a VM instance id (used for sequences): {ps.get('records_with_instance_id', 0):,}",
          "- Multi-line tracebacks / XML dumps are counted as continuation lines and skipped safely.", "",
          "## 3. Key events and metrics"]
    for ds, d in m.get("datasets", {}).items():
        L.append(f"### {ds}")
        L.append(f"- Records: {d['total_records']:,}; levels: {d['level_distribution']}")
        L.append(f"- Errors per 1000 records by label: {d['errors_per_1000_records_by_label']}")
        L.append(f"- Event types seen only in abnormal runs: {len(d['event_types_only_in_abnormal'])}")
        if "api" in d:
            L.append(f"- nova-api: {d['api']['requests']} requests, median latency {d['api']['latency_s_median']} s, "
                     f"p95 {d['api']['latency_s_p95']} s, status codes {d['api']['status_codes']}")
        L.append(f"- Time range: {d['time_range']}")
    L += ["", "## 4. Sequence validation and dataset quality"]
    for ds, v in m.get("ait_validation", {}).items():
        s = v["ait_separability"]
        L.append(f"- **{ds}**: AIT has {v['ait_normal_sequences']} normal / {v['ait_abnormal_sequences']} abnormal "
                 f"sequences; {s['identical_to_a_normal_sequence']} abnormal sequences are identical to a normal one "
                 f"-> max recall for any sequence method = {s['max_possible_recall_for_sequence_methods']:.1%}. "
                 f"Our parser produced: {v.get('our_sequences_by_label', '-')}")
    L += ["", "## 5. Anomaly detection (measured on held-out data)", a.get("note", ""), "",
          "| Evaluation | Train normal | Test normal | Test anomaly | Precision | Recall | F1 | Accuracy | FPR |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, e in a.get("evaluations", {}).items():
        x = e["ensemble"]
        L.append(f"| {k} | {e['train_normal_sequences']} | {e['test_normal']} | {e['test_anomaly']} | {x['precision']}"
                 f" | {x['recall']} | {x['f1']} | {x['accuracy']} | {x['false_positive_rate']} |")
    L += ["", "Per-method F1:"]
    for k, e in a.get("evaluations", {}).items():
        L.append(f"- {k}: " + ", ".join(f"{mm} {v['f1']}" for mm, v in e["per_method"].items()))
    L += ["", "Top anomalies with explanation:"]
    for t in a.get("top_anomalies", [])[:3]:
        L.append(f"- {t['seq_id']} ({t['severity']}, score {t['anomaly_score']}): {t['reasons'][:300]}")
    L += ["", "## 6. Limitations",
          "- Kalaki logs have no timestamps, so no time-based detection on them; LogHub has timestamps but its "
          "public abnormal sequences are almost identical to normal ones.",
          "- Labels are per failure scenario / VM instance, not per line.",
          "- No CPU / memory time series exist in these logs; only nova's own reported durations and API latency.",
          "- Historical, offline analysis: no live integration (out of scope).", "",
          "## 7. Handover to Day 2",
          "outputs/anomalies.csv (scored sequences + reasons + evidence lines), outputs/sequences.csv, "
          "outputs/structured_logs.csv and outputs/metrics.json have stable columns for the Correlation, "
          "Prediction and Advisor agents."]
    (REPORTS / "milestone1_report.md").write_text("\n".join(L), encoding="utf-8")
    log.info("reports/milestone1_report.md written")
