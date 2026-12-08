"""Automated tests for Phase 2 Hybrid Anomaly Detection Engine."""
from pathlib import Path

from models.hybrid_anomaly_engine import SCORE_SEMANTICS, load_engine
from utils.config import OUT
from utils.data_interface import get_vm_logs, get_vm_sequences, query_logs


def test_saved_kalaki_engine_and_incremental_inference():
    engine = load_engine(Path(OUT) / "models" / "kalaki_hybrid_engine.pkl")

    # 1. Normal VM prefix (only currently observed first 5 records)
    norm_seq = get_vm_sequences(dataset="kalaki", label="Normal").iloc[0]["seq_id"]
    norm_logs = get_vm_logs(norm_seq, dataset="kalaki").head(5)
    res_norm = engine.score_records(norm_logs, window_id=f"{norm_seq}_prefix5")

    required_keys = {
        "anomaly_score", "alert_decision", "severity", "triggered_detectors",
        "observed_features", "normal_baseline", "supporting_records", "score_semantics",
    }
    assert required_keys.issubset(res_norm.keys())
    assert "NOT a failure probability" in res_norm["score_semantics"]
    assert res_norm["score_semantics"] == SCORE_SEMANTICS

    # 2. Abnormal VM records (dhcp_off)
    abn_seq = get_vm_sequences(dataset="kalaki", label="Anomaly", scenario="dhcp_off").iloc[0]["seq_id"]
    abn_logs = get_vm_logs(abn_seq, dataset="kalaki")
    res_abn = engine.score_records(abn_logs, window_id=abn_seq)
    assert res_abn["alert_decision"] is True
    assert res_abn["anomaly_score"] >= 50
    assert len(res_abn["triggered_detectors"]) >= 1
    assert len(res_abn["supporting_records"]) >= 1

    # 3. Zero label leakage check: mutating file_label/scenario/source_file must not alter score
    mutated = abn_logs.copy()
    mutated["file_label"] = "Normal"
    mutated["scenario"] = "normal_vm_create"
    mutated["source_file"] = "fake.log"
    res_mut = engine.score_records(mutated, window_id="leakage_test")
    assert res_mut["anomaly_score"] == res_abn["anomaly_score"]
    assert res_mut["alert_decision"] == res_abn["alert_decision"]
    assert res_mut["triggered_detectors"] == res_abn["triggered_detectors"]


def test_saved_loghub_engine_incremental():
    engine = load_engine(Path(OUT) / "models" / "loghub_timewindow_engine.pkl")
    sample = query_logs(dataset="loghub", limit=25)
    res = engine.score_records(sample, window_id="loghub_sample_25")
    assert 0 <= res["anomaly_score"] <= 100
    assert isinstance(res["alert_decision"], bool)
    assert "api_latency_median_ms" in res["observed_features"]
    assert "api_latency_median_ms" in res["normal_baseline"]


if __name__ == "__main__":
    test_saved_kalaki_engine_and_incremental_inference()
    test_saved_loghub_engine_incremental()
    print("All Phase 2 Hybrid Anomaly Engine tests PASSED!")
