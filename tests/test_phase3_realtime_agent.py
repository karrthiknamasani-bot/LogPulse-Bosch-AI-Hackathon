"""Automated tests for Phase 3 Real-Time Historical Log Replay & Log Analysis Agent."""
from pathlib import Path

from agents.realtime_log_agent import REPLAY_MODE_LABEL, RealtimeLogAnalysisAgent
from utils.config import OUT


REQUIRED_ALERT_KEYS = {
    "alert_id", "dataset", "component", "instance_id", "request_id",
    "timestamp_or_position", "first_flagged_event_pos", "anomaly_category",
    "anomaly_score", "severity", "observed_value", "normal_baseline",
    "triggered_detectors", "supporting_raw_logs", "source_references",
    "explanation", "explanation_source",
}


def test_controls_and_partial_sequence_detection():
    agent = RealtimeLogAnalysisAgent(dataset="kalaki", scenario="dhcp_off", replay_speed=50, dedup_cooldown_batches=3)
    assert agent.state == "IDLE"
    assert "Historical Log Replay" in REPLAY_MODE_LABEL

    # Start + Pause + Resume
    agent.start()
    assert agent.state == "RUNNING"
    agent.step()
    assert agent.cursor == 50
    agent.pause()
    assert agent.state == "PAUSED"
    assert agent.step() == []  # paused must not advance
    agent.resume()
    assert agent.state == "RUNNING"

    # Change speed and run to completion
    agent.set_speed(250)
    while agent.state != "COMPLETED":
        agent.step()

    assert agent.progress_pct == 100.0
    assert len(agent.alerts) > 0
    assert agent.dedup_suppressed > 0  # deduplication prevented alert flooding

    # Verify alert schema and partial sequence position
    sample = agent.alerts[0]
    assert REQUIRED_ALERT_KEYS.issubset(sample.keys())
    assert len(sample["supporting_raw_logs"]) >= 1
    assert len(sample["source_references"]) >= 1
    assert sample["first_flagged_event_pos"] >= 2
    assert sample["explanation_source"] == "deterministic"

    # Reset
    agent.reset()
    assert agent.cursor == 0
    assert agent.state == "IDLE"
    assert len(agent.alerts) == 0


def test_loghub_replay_has_timestamps():
    agent = RealtimeLogAnalysisAgent(dataset="loghub", scenario="injected_failure", replay_speed=500)
    agent.start()
    for _ in range(5):
        agent.step()
    assert agent.cursor == 2500
    assert "2017-" in agent.current_position_label


def test_day2_exports_exist():
    for fname in ("realtime_alerts.json", "realtime_alerts.csv", "realtime_summary.json"):
        p = Path(OUT) / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty export: {p}"


if __name__ == "__main__":
    test_controls_and_partial_sequence_detection()
    test_loghub_replay_has_timestamps()
    test_day2_exports_exist()
    print("All Phase 3 Realtime Log Analysis Agent tests PASSED!")
