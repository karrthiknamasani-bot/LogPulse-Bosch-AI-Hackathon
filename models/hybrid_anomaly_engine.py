"""
Phase 2: Hybrid Anomaly Detection Engine for LogPulse (AIOps).

Uses the dedicated FeatureExtractor (models/feature_engineering.py) identically
for training and real-time incremental inference, combining 5 signals:
  1. isolation_forest  - ML outlier detector on engineered + scaled features
  2. rolling_mad       - Robust statistical detector using Median Absolute Deviation (MAD)
  3. unseen_event      - Event template IDs never observed in normal training
  4. unseen_transition - Event bigrams (A -> B) never observed in normal training
  5. freq_length       - Event frequency and sequence-length z-score deviations
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

from models.feature_engineering import CORE_FEATURE_NAMES, FeatureExtractor
from utils.evaluation import binary_metrics

DETECTORS = ["isolation_forest", "rolling_mad", "unseen_event", "unseen_transition", "freq_length"]
WEIGHTS = {
    "unseen_event": 35,
    "unseen_transition": 25,
    "rolling_mad": 15,
    "freq_length": 10,
    "isolation_forest": 15,
}
SCORE_SEMANTICS = "Anomaly deviation score (0-100) relative to normal baseline; NOT a failure probability."


def _records_to_windows_from_sequences(
    df: pd.DataFrame,
    seq_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Group structured logs into per-VM sequence windows (preserving evaluation metadata separately)."""
    d = df[df["instance_id"] != ""].copy()
    d["_order"] = np.arange(len(d))
    grouped = {inst: g.sort_values("_order") for inst, g in d.groupby("instance_id", sort=False)}
    windows = []
    for r in seq_df.itertuples():
        g = grouped.get(r.seq_id)
        if g is None or g.empty:
            continue
        windows.append({
            "window_id": r.seq_id,
            "label": r.label,
            "scenario": r.scenario,
            "records": g,
        })
    return windows


def build_rolling_time_windows(
    df: pd.DataFrame,
    freq: str = "5min",
) -> list[dict[str, Any]]:
    """Build chronological rolling time windows for timestamped LogHub records (never mixing files)."""
    d = df[df["timestamp"].notna()].sort_values("timestamp").copy()
    windows = []
    for (src, lab, sc), fg in d.groupby(["source_file", "file_label", "scenario"], sort=False):
        for win_ts, g in fg.set_index("timestamp").groupby(pd.Grouper(freq=freq)):
            if g.empty:
                continue
            windows.append({
                "window_id": f"{src}@{win_ts.isoformat()}",
                "timestamp": win_ts,
                "label": lab,
                "scenario": sc,
                "records": g.reset_index(),
            })
    windows.sort(key=lambda w: w["timestamp"])
    return windows


class HybridAnomalyDetector:
    """
    Hybrid AIOps anomaly detector combining IsolationForest, Robust MAD,
    Unseen Events, Unseen Transitions, and Event Frequency/Length deviations.
    """

    def __init__(
        self,
        mad_z: float = 4.0,
        len_z: float = 3.5,
        freq_z: float = 4.0,
        if_quantile: float = 0.01,
        seed: int = 42,
    ):
        self.mad_z = mad_z
        self.len_z = len_z
        self.freq_z = freq_z
        self.if_quantile = if_quantile
        self.seed = seed

        self.extractor = FeatureExtractor()
        self.num_med: np.ndarray = np.array([])
        self.num_mad: np.ndarray = np.array([])
        self.len_med: float = 0.0
        self.len_scale: float = 1.0
        self.len_range: tuple[int, int] = (0, 0)
        self.cnt_mean: np.ndarray = np.array([])
        self.cnt_std: np.ndarray = np.array([])
        self.iforest: IsolationForest | None = None
        self.if_threshold: float = 0.0
        self.baseline_summary: dict[str, Any] = {}
        self.templates: dict[int, str] = {}

    def fit(self, train_windows: list[dict[str, Any]], templates: dict[int, str] | None = None) -> "HybridAnomalyDetector":
        if len(train_windows) < 5:
            raise ValueError("Need at least 5 normal training windows to fit HybridAnomalyDetector.")
        self.templates = templates or {}

        # Fit dedicated FeatureExtractor strictly on normal training windows
        self.extractor.fit(train_windows)
        tr = self.extractor.transform_windows(train_windows)
        X_core = tr["X_core"]
        X_cnt = tr["X_cnt"]
        X_if = tr["X_if"]

        # Robust MAD baselines on raw core features (min scale 1.0 to avoid noisy zero-variance flags)
        self.num_med = np.median(X_core, axis=0)
        abs_dev = np.abs(X_core - self.num_med)
        self.num_mad = np.maximum(1.4826 * np.median(abs_dev, axis=0), 1.0)

        lengths = X_core[:, 0]
        self.len_med = float(np.median(lengths))
        self.len_scale = float(max(1.4826 * np.median(np.abs(lengths - self.len_med)), 1.0))
        self.len_range = (int(lengths.min()), int(lengths.max()))

        self.cnt_mean = X_cnt.mean(axis=0)
        self.cnt_std = np.maximum(X_cnt.std(axis=0), 0.5)

        # Isolation Forest on scaled engineered + template features
        self.iforest = IsolationForest(n_estimators=200, random_state=self.seed, n_jobs=1).fit(X_if)
        if_train_scores = self.iforest.decision_function(X_if)
        self.if_threshold = float(np.quantile(if_train_scores, self.if_quantile))

        self.baseline_summary = {
            fname: round(float(self.num_med[j]), 4)
            for j, fname in enumerate(CORE_FEATURE_NAMES)
        }
        self.baseline_summary["normal_length_range"] = list(self.len_range)
        self.baseline_summary["normal_vocab_size"] = len(self.extractor.vocab)
        self.baseline_summary["normal_transition_count"] = len(self.extractor.bigrams)
        return self

    def score_windows(self, windows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Score a list of windows using the identical FeatureExtractor pipeline."""
        if self.iforest is None or not self.extractor.fitted:
            raise RuntimeError("Model must be fitted before calling score_windows.")

        tr = self.extractor.transform_windows(windows)
        X_core = tr["X_core"]
        X_cnt = tr["X_cnt"]
        X_if = tr["X_if"]
        feats = tr["features"]
        if_scores = self.iforest.decision_function(X_if)

        results = []
        for i, w in enumerate(windows):
            f = feats[i]
            num = f["numeric"]
            unseen_ev = f["unseen_events"]
            unseen_bg = f["unseen_transitions"]

            # Detector 1: Isolation Forest on engineered features
            flag_if = bool(if_scores[i] < self.if_threshold)

            # Detector 2: Robust MAD across core engineered operational features
            mad_z_vec = np.abs(X_core[i] - self.num_med) / self.num_mad
            max_mad_idx = int(np.argmax(mad_z_vec))
            max_mad_z = float(mad_z_vec[max_mad_idx])
            flag_mad = bool(max_mad_z > self.mad_z)

            # Detector 3: Unseen Event Templates
            flag_unseen_ev = bool(unseen_ev)

            # Detector 4: Unseen Transitions
            flag_unseen_bg = bool(unseen_bg)

            # Detector 5: Event Frequency / Sequence Length deviation
            lz = float((num["log_volume"] - self.len_med) / self.len_scale)
            fz = (X_cnt[i] - self.cnt_mean) / self.cnt_std
            max_freq_idx = int(np.argmax(np.abs(fz))) if len(fz) else 0
            max_freq_z = float(fz[max_freq_idx]) if len(fz) else 0.0
            flag_freq_len = bool(abs(lz) > self.len_z or (len(fz) and abs(max_freq_z) > self.freq_z))

            flags = {
                "isolation_forest": flag_if,
                "rolling_mad": flag_mad,
                "unseen_event": flag_unseen_ev,
                "unseen_transition": flag_unseen_bg,
                "freq_length": flag_freq_len,
            }

            weak_votes = int(flag_if) + int(flag_mad) + int(flag_freq_len)
            alert_decision = bool(flag_unseen_ev or flag_unseen_bg or weak_votes >= 2)

            anomaly_score = int(min(100, sum(WEIGHTS[k] for k, v in flags.items() if v)))
            if_margin = max(0.0, self.if_threshold - float(if_scores[i])) * 100.0
            continuous_score = float(anomaly_score) + 0.1 * min(max_mad_z, 20.0) + 0.1 * min(if_margin, 20.0)

            severity = (
                "High severity" if (flag_unseen_ev and anomaly_score >= 50) or anomaly_score >= 65
                else "Warning" if alert_decision
                else "Warning" if anomaly_score > 0
                else "Normal"
            )

            triggered = [k for k, v in flags.items() if v]
            recs = w["records"]
            ev_mask = recs["level"].isin(["ERROR", "CRITICAL", "WARNING"]) | recs["event_id"].isin(unseen_ev)
            pick = recs[ev_mask].head(3)
            if pick.empty:
                pick = recs.tail(2)
            supporting = [
                {
                    "source_file": str(r.source_file),
                    "line_no": int(r.line_no),
                    "level": str(r.level),
                    "component": str(r.component),
                    "event_id": int(r.event_id),
                    "content": str(r.content)[:180],
                }
                for r in pick.itertuples()
            ]

            # Top contributing features by MAD Z-score
            top_contrib_idx = np.argsort(-mad_z_vec)[:5]
            top_contributing_features = [
                {
                    "feature": CORE_FEATURE_NAMES[idx],
                    "observed": round(float(X_core[i, idx]), 4),
                    "baseline": round(float(self.num_med[idx]), 4),
                    "mad_z": round(float(mad_z_vec[idx]), 2),
                }
                for idx in top_contrib_idx
            ]

            results.append({
                "window_id": w["window_id"],
                "anomaly_score": anomaly_score,
                "continuous_score": round(continuous_score, 4),
                "alert_decision": alert_decision,
                "severity": severity,
                "triggered_detectors": triggered,
                "score_semantics": SCORE_SEMANTICS,
                "observed_features": {k: round(v, 4) for k, v in num.items()},
                "normal_baseline": self.baseline_summary,
                "top_contributing_features": top_contributing_features,
                "supporting_records": supporting,
                "flags": {k: int(v) for k, v in flags.items()},
                "iforest_score": round(float(if_scores[i]), 5),
                "max_mad_z": round(max_mad_z, 2),
                "length_z": round(lz, 2),
                "max_freq_z": round(max_freq_z, 2),
                "unseen_events": unseen_ev,
                "n_unseen_transitions": len(unseen_bg),
            })
        return results

    def score_records(self, records_df: pd.DataFrame, window_id: str = "live_window") -> dict[str, Any]:
        """Incremental inference interface accepting ONLY currently observed records."""
        if records_df.empty:
            raise ValueError("records_df must contain at least 1 observed log record.")
        return self.score_windows([{"window_id": window_id, "records": records_df}])[0]


def evaluate_detector_suite(
    model: HybridAnomalyDetector,
    test_windows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate all 5 individual detectors + hybrid detector with per-detector latency & PR-AUC."""
    y_true = np.array([w["label"] == "Anomaly" for w in test_windows], dtype=bool)

    t0 = time.perf_counter()
    tr = model.extractor.transform_windows(test_windows)
    feat_ms = (time.perf_counter() - t0) * 1000.0
    X_core, X_cnt, X_if, feats = tr["X_core"], tr["X_cnt"], tr["X_if"], tr["features"]

    # Time each detector individually
    t_if = time.perf_counter()
    if_scores = model.iforest.decision_function(X_if)
    flag_if_arr = if_scores < model.if_threshold
    if_ms = (time.perf_counter() - t_if) * 1000.0

    t_mad = time.perf_counter()
    mad_z_mat = np.abs(X_core - model.num_med) / model.num_mad
    max_mad_arr = mad_z_mat.max(axis=1)
    flag_mad_arr = max_mad_arr > model.mad_z
    mad_ms = (time.perf_counter() - t_mad) * 1000.0

    t_ue = time.perf_counter()
    ue_cnt_arr = np.array([len(f["unseen_events"]) for f in feats], dtype=float)
    flag_ue_arr = ue_cnt_arr > 0
    ue_ms = (time.perf_counter() - t_ue) * 1000.0

    t_ut = time.perf_counter()
    ut_cnt_arr = np.array([len(f["unseen_transitions"]) for f in feats], dtype=float)
    flag_ut_arr = ut_cnt_arr > 0
    ut_ms = (time.perf_counter() - t_ut) * 1000.0

    t_fl = time.perf_counter()
    lz_arr = (X_core[:, 0] - model.len_med) / model.len_scale
    fz_mat = (X_cnt - model.cnt_mean) / model.cnt_std
    max_fz_arr = np.abs(fz_mat).max(axis=1) if fz_mat.shape[1] else np.zeros(len(test_windows))
    flag_fl_arr = (np.abs(lz_arr) > model.len_z) | (max_fz_arr > model.freq_z)
    fl_ms = (time.perf_counter() - t_fl) * 1000.0

    t_hyb = time.perf_counter()
    scored = model.score_windows(test_windows)
    hybrid_total_ms = (time.perf_counter() - t_hyb) * 1000.0

    has_both_classes = (y_true.sum() > 0) and ((~y_true).sum() > 0)

    def _pack(y_pred: np.ndarray, cont_scores: np.ndarray | None, det_ms: float) -> dict[str, Any]:
        m = binary_metrics(y_true, y_pred)
        m["pr_auc"] = round(float(average_precision_score(y_true.astype(int), cont_scores)), 4) if (
            has_both_classes and cont_scores is not None
        ) else None
        m["inference_latency_ms"] = round(det_ms, 2)
        return m

    hybrid_pred = np.array([r["alert_decision"] for r in scored], dtype=bool)
    hybrid_cont = np.array([r["continuous_score"] for r in scored], dtype=float)
    hybrid_metrics = _pack(hybrid_pred, hybrid_cont, hybrid_total_ms)

    per_detector = {
        "isolation_forest": _pack(flag_if_arr, -if_scores, feat_ms + if_ms),
        "rolling_mad": _pack(flag_mad_arr, max_mad_arr, feat_ms + mad_ms),
        "unseen_event": _pack(flag_ue_arr, ue_cnt_arr, feat_ms + ue_ms),
        "unseen_transition": _pack(flag_ut_arr, ut_cnt_arr, feat_ms + ut_ms),
        "freq_length": _pack(flag_fl_arr, np.maximum(np.abs(lz_arr), max_fz_arr), feat_ms + fl_ms),
    }

    return {
        "test_windows": int(len(test_windows)),
        "test_normal": int((~y_true).sum()),
        "test_anomaly": int(y_true.sum()),
        "feature_extraction_ms": round(feat_ms, 2),
        "inference_latency_total_ms": round(hybrid_total_ms, 2),
        "inference_latency_per_window_ms": round(hybrid_total_ms / max(len(test_windows), 1), 4),
        "hybrid": hybrid_metrics,
        "per_detector": per_detector,
        "scored_results": scored,
    }


def save_engine(model: HybridAnomalyDetector, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_engine(path: Path) -> HybridAnomalyDetector:
    return joblib.load(path)
