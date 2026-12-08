"""Verify complete Feature Extraction & Engineering pipeline before training & live inference."""
import numpy as np

from models.feature_engineering import CORE_FEATURE_NAMES, FEATURE_CATALOG, FeatureExtractor
from models.hybrid_anomaly_engine import _records_to_windows_from_sequences
from utils.data_interface import get_vm_sequences, load_structured_logs


def test_feature_extractor_pipeline():
    k_df = load_structured_logs(dataset="kalaki")
    k_seq = get_vm_sequences(dataset="kalaki")
    wins = _records_to_windows_from_sequences(k_df, k_seq)
    norm_wins = [w for w in wins if w["label"] == "Normal"]
    anom_wins = [w for w in wins if w["label"] == "Anomaly"]

    fe = FeatureExtractor().fit(norm_wins[:200])
    assert fe.fitted
    assert len(fe.vocab) > 0 and len(fe.bigrams) > 0

    # Verify batch transform vs single incremental transform produce identical vectors
    batch_out = fe.transform_windows([anom_wins[0]])
    live_out = fe.transform_records(anom_wins[0]["records"], window_id=anom_wins[0]["window_id"])
    assert np.allclose(batch_out["X_if"], live_out["X_if"])
    assert batch_out["X_core"].shape == (1, len(CORE_FEATURE_NAMES))

    # Verify zero label leakage (mutating file_label/scenario/source_file must not change X_if)
    mut_df = anom_wins[0]["records"].copy()
    mut_df["file_label"] = "Normal"
    mut_df["scenario"] = "normal_vm_create"
    mut_df["source_file"] = "fake.log"
    mut_out = fe.transform_records(mut_df, window_id="leakage_check")
    assert np.allclose(live_out["X_if"], mut_out["X_if"])

    # Verify LogHub temporal & performance features populate while Kalaki temporal features stay 0
    l_df = load_structured_logs(dataset="loghub", limit=200)
    l_out = fe.transform_records(l_df, window_id="loghub_200")
    assert l_out["features"][0]["numeric"]["window_duration_s"] >= 0.0
    assert l_out["features"][0]["numeric"]["api_latency_median_ms"] > 0.0
    assert live_out["features"][0]["numeric"]["window_duration_s"] == 0.0
    assert len(FEATURE_CATALOG) == 27
    print("All Feature Engineering pipeline tests PASSED!")


if __name__ == "__main__":
    test_feature_extractor_pipeline()
