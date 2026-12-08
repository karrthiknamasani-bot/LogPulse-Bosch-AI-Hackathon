"""
Phase 3: Real-Time Historical Log Replay & Log Analysis Agent for LogPulse.

IMPORTANT:
- This system performs Historical Log Replay over recorded OpenStack logs
  (NOT a live production OpenStack connection).
- Performs actual incremental inference via Phase 2 HybridAnomalyDetector
  (never uses precomputed anomaly scores or labels).
- Supports optional Gemini API plain-English explanation when GEMINI_API_KEY
  is configured in environment variables, with deterministic fallback.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import pandas as pd

from models.hybrid_anomaly_engine import SCORE_SEMANTICS, HybridAnomalyDetector, load_engine
from utils.config import OUT, get_logger
from utils.data_interface import VALID_DATASETS, load_structured_logs

log = get_logger("RealtimeLogAgent")
REPLAY_MODE_LABEL = "Historical Log Replay (Offline OpenStack Telemetry — Not a Live Production Connection)"


def _categorize_anomaly(triggered: list[str]) -> str:
    if "unseen_event" in triggered:
        return "Unseen Error / Event Template"
    if "unseen_transition" in triggered:
        return "Unexpected Lifecycle Transition"
    if "rolling_mad" in triggered or "freq_length" in triggered:
        return "Operational Volume / Rate Deviation"
    if "isolation_forest" in triggered:
        return "Multi-Feature Profile Outlier"
    return "Normal Behaviour"


def _deterministic_explanation(alert: dict[str, Any]) -> str:
    obs = alert["observed_value"]
    base = alert["normal_baseline"]
    det = ", ".join(alert["triggered_detectors"]) or "none"
    parts = [
        f"{alert['severity']} anomaly (score {alert['anomaly_score']}/100, deviation index — not a failure probability) "
        f"detected by [{det}] on {alert['dataset']} component `{alert['component']}`."
    ]
    if obs.get("unseen_event_count", 0) > 0:
        parts.append(f"Observed {int(obs['unseen_event_count'])} unseen event template(s) absent from normal baseline.")
    if obs.get("unseen_transition_count", 0) > 0:
        parts.append(f"Observed {int(obs['unseen_transition_count'])} unexpected event transition(s).")
    if obs.get("error_count", 0) > base.get("error_count", 0):
        parts.append(
            f"Error count is {int(obs['error_count'])} (baseline median {base.get('error_count', 0)})."
        )
    if obs.get("api_latency_median_ms", 0) > 0:
        parts.append(
            f"API median latency {obs['api_latency_median_ms']:.1f} ms "
            f"(baseline {base.get('api_latency_median_ms', 0):.1f} ms)."
        )
    return " ".join(parts)


def _optional_gemini_explanation(alert: dict[str, Any], timeout_s: float = 4.0) -> tuple[str, str]:
    """
    Optionally enrich structured anomaly evidence with Gemini API in simple English.
    Never exposes API key, never invents evidence, never alters anomaly scores.
    Falls back to deterministic explanation if unavailable.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return _deterministic_explanation(alert), "deterministic"

    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    prompt = (
        "You are an AIOps assistant. Explain this OpenStack log anomaly in 2 concise sentences of plain English "
        "using ONLY the provided facts. Do not invent causes, CPU/memory metrics, or probabilities.\n"
        f"Dataset: {alert['dataset']}, Component: {alert['component']}, Severity: {alert['severity']}, "
        f"Score: {alert['anomaly_score']}/100, Detectors: {alert['triggered_detectors']}, "
        f"Observed: {alert['observed_value']}, Baseline: {alert['normal_baseline']}, "
        f"Evidence: {alert['supporting_raw_logs'][:2]}"
    )
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        if text:
            return text, f"gemini:{model}"
    except (urllib.error.URLError, KeyError, IndexError, TimeoutError, json.JSONDecodeError):
        pass
    return _deterministic_explanation(alert), "deterministic"


class RealtimeLogAnalysisAgent:
    """
    Stateful, bounded-memory Historical Log Replay & Incremental Anomaly Agent.
    """

    def __init__(
        self,
        dataset: str = "kalaki",
        scenario: str = "all",
        replay_speed: int = 25,
        max_window_records: int = 120,
        max_alerts: int = 500,
        dedup_cooldown_batches: int = 10,
        use_gemini: bool = False,
    ):
        if dataset not in VALID_DATASETS:
            raise ValueError(f"Unknown dataset '{dataset}'. Expected one of {VALID_DATASETS}.")
        self.dataset = dataset
        self.scenario = scenario
        self.replay_speed = max(1, int(replay_speed))
        self.max_window_records = max_window_records
        self.max_alerts = max_alerts
        self.dedup_cooldown_batches = dedup_cooldown_batches
        self.use_gemini = use_gemini

        model_file = "kalaki_hybrid_engine.pkl" if dataset == "kalaki" else "loghub_timewindow_engine.pkl"
        self.engine: HybridAnomalyDetector = load_engine(OUT / "models" / model_file)

        self._stream_df = self._load_stream(dataset, scenario)
        self.total_records = len(self._stream_df)
        self.reset()

    @staticmethod
    def _load_stream(dataset: str, scenario: str) -> pd.DataFrame:
        cols = [
            "dataset", "line_no", "source_file", "scenario", "timestamp", "level",
            "component", "request_id", "instance_id", "event_id", "event_template",
            "api_latency_s", "spawn_seconds", "content",
        ]
        df = load_structured_logs(dataset=dataset, columns=cols)
        if scenario and scenario != "all":
            df = df[df["scenario"] == scenario]
        if dataset == "loghub" and df["timestamp"].notna().any():
            df = df.sort_values(["timestamp", "line_no"], kind="stable")
        return df.reset_index(drop=True)

    def reset(self) -> None:
        self.cursor: int = 0
        self.batch_num: int = 0
        self.state: str = "IDLE"  # IDLE | RUNNING | PAUSED | COMPLETED
        self.current_position_label: str = "Not started"
        self.vm_buffers: dict[str, deque] = defaultdict(lambda: deque(maxlen=self.max_window_records))
        self.rolling_buffer: deque = deque(maxlen=self.max_window_records)
        self.alerts: deque = deque(maxlen=self.max_alerts)
        self.alert_counter: int = 0
        self.dedup_suppressed: int = 0
        self._last_alert_batch: dict[tuple, int] = {}
        self.first_flagged_pos_by_vm: dict[str, int] = {}

    def start(self) -> None:
        if self.cursor >= self.total_records:
            self.reset()
        self.state = "RUNNING"

    def pause(self) -> None:
        if self.state == "RUNNING":
            self.state = "PAUSED"

    def resume(self) -> None:
        if self.state == "PAUSED":
            self.state = "RUNNING"

    def set_speed(self, records_per_tick: int) -> None:
        self.replay_speed = max(1, int(records_per_tick))

    @property
    def progress_pct(self) -> float:
        return round(100.0 * self.cursor / max(self.total_records, 1), 2)

    def step(self, batch_size: int | None = None) -> list[dict[str, Any]]:
        """Process the next batch of historical records incrementally."""
        if self.state in ("PAUSED", "COMPLETED") or self.cursor >= self.total_records:
            if self.cursor >= self.total_records:
                self.state = "COMPLETED"
            return []

        if self.state == "IDLE":
            self.state = "RUNNING"

        n = max(1, int(batch_size or self.replay_speed))
        batch = self._stream_df.iloc[self.cursor:self.cursor + n]
        self.cursor += len(batch)
        self.batch_num += 1

        if self.cursor >= self.total_records:
            self.state = "COMPLETED"

        # Update current timestamp or event position
        last_row = batch.iloc[-1]
        if self.dataset == "loghub" and pd.notna(last_row["timestamp"]):
            self.current_position_label = str(last_row["timestamp"])
        else:
            self.current_position_label = f"event_pos:{self.cursor:,} ({last_row['source_file']}:{int(last_row['line_no'])})"

        # 1. Receive new records & update bounded rolling buffers
        touched_vms = set()
        for row in batch.to_dict("records"):
            self.rolling_buffer.append(row)
            inst = str(row.get("instance_id") or "")
            if inst:
                self.vm_buffers[inst].append(row)
                touched_vms.add(inst)

        # Bound vm_buffers dict size so memory never grows unbounded
        if len(self.vm_buffers) > 1000:
            oldest_keys = list(self.vm_buffers.keys())[:200]
            for k in oldest_keys:
                if k not in touched_vms:
                    self.vm_buffers.pop(k, None)

        # 2. Run actual incremental inference on touched VM windows (Kalaki) or rolling window (LogHub)
        new_alerts: list[dict[str, Any]] = []
        if self.dataset == "kalaki":
            eval_targets = [(vm, pd.DataFrame(list(self.vm_buffers[vm]))) for vm in sorted(touched_vms)]
        else:
            eval_targets = [("rolling_window", pd.DataFrame(list(self.rolling_buffer)))] if self.rolling_buffer else []

        for target_id, win_df in eval_targets:
            if len(win_df) < 2:
                continue
            res = self.engine.score_records(win_df, window_id=target_id)
            if not res["alert_decision"]:
                continue

            # Track first flagged event position within VM sequence (since Kalaki has no onset timestamps)
            if target_id not in self.first_flagged_pos_by_vm:
                self.first_flagged_pos_by_vm[target_id] = len(win_df)

            # Deduplicate identical alerts within cooldown window
            dedup_key = (
                self.dataset,
                target_id,
                tuple(sorted(res["triggered_detectors"])),
                res["severity"],
            )
            last_b = self._last_alert_batch.get(dedup_key, -9999)
            if (self.batch_num - last_b) < self.dedup_cooldown_batches:
                self.dedup_suppressed += 1
                continue
            self._last_alert_batch[dedup_key] = self.batch_num

            self.alert_counter += 1
            last_rec = win_df.iloc[-1]
            req_ids = [x for x in win_df["request_id"].astype(str).unique() if x]
            supp = res["supporting_records"]

            alert = {
                "alert_id": f"LP-ALT-{self.alert_counter:04d}",
                "dataset": self.dataset,
                "component": str(last_rec["component"]),
                "instance_id": target_id if target_id != "rolling_window" else str(last_rec.get("instance_id") or ""),
                "request_id": req_ids[0] if req_ids else "",
                "timestamp_or_position": self.current_position_label,
                "first_flagged_event_pos": self.first_flagged_pos_by_vm[target_id],
                "anomaly_category": _categorize_anomaly(res["triggered_detectors"]),
                "anomaly_score": res["anomaly_score"],
                "severity": res["severity"],
                "observed_value": res["observed_features"],
                "normal_baseline": res["normal_baseline"],
                "triggered_detectors": res["triggered_detectors"],
                "supporting_raw_logs": [s["content"] for s in supp],
                "source_references": [f"{s['source_file']}:{s['line_no']}" for s in supp],
                "score_semantics": SCORE_SEMANTICS,
            }
            if self.use_gemini:
                exp, exp_src = _optional_gemini_explanation(alert)
            else:
                exp, exp_src = _deterministic_explanation(alert), "deterministic"
            alert["explanation"] = exp
            alert["explanation_source"] = exp_src

            self.alerts.appendleft(alert)
            new_alerts.append(alert)

        return new_alerts

    def export_alerts(self, prefix: str = "realtime") -> dict[str, Path]:
        """Store alerts and summary for Day 2 correlation and prediction."""
        alerts_list = list(self.alerts)
        json_path = OUT / f"{prefix}_alerts.json"
        csv_path = OUT / f"{prefix}_alerts.csv"
        sum_path = OUT / f"{prefix}_summary.json"

        json_path.write_text(json.dumps(alerts_list, indent=2), encoding="utf-8")

        if alerts_list:
            flat = []
            for a in alerts_list:
                flat.append({
                    **{k: v for k, v in a.items() if k not in ("observed_value", "normal_baseline", "triggered_detectors", "supporting_raw_logs", "source_references")},
                    "triggered_detectors": ",".join(a["triggered_detectors"]),
                    "source_references": " | ".join(a["source_references"]),
                    "supporting_raw_logs": " || ".join(a["supporting_raw_logs"]),
                })
            pd.DataFrame(flat).to_csv(csv_path, index=False)
        else:
            pd.DataFrame(columns=["alert_id", "dataset", "component", "instance_id", "severity", "anomaly_score"]).to_csv(csv_path, index=False)

        summary = {
            "mode": REPLAY_MODE_LABEL,
            "dataset": self.dataset,
            "scenario": self.scenario,
            "records_processed": self.cursor,
            "total_records": self.total_records,
            "progress_pct": self.progress_pct,
            "alerts_emitted": len(alerts_list),
            "alerts_dedup_suppressed": self.dedup_suppressed,
            "severity_counts": pd.Series([a["severity"] for a in alerts_list]).value_counts().to_dict() if alerts_list else {},
            "category_counts": pd.Series([a["anomaly_category"] for a in alerts_list]).value_counts().to_dict() if alerts_list else {},
        }
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return {"json": json_path, "csv": csv_path, "summary": sum_path}


def main():
    # Default CLI run: replay Kalaki dhcp_off failure scenario and export Day 2 alerts
    agent = RealtimeLogAnalysisAgent(dataset="kalaki", scenario="dhcp_off", replay_speed=200)
    agent.start()
    while agent.state != "COMPLETED":
        agent.step()
    paths = agent.export_alerts()
    log.info(
        f"Replay complete: {agent.cursor:,}/{agent.total_records:,} records | "
        f"Alerts emitted: {len(agent.alerts)} | Dedup suppressed: {agent.dedup_suppressed}"
    )
    log.info(f"Saved: {paths['json'].name}, {paths['csv'].name}, {paths['summary'].name}")


if __name__ == "__main__":
    main()
