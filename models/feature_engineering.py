"""
Phase 2: Dedicated Feature Extraction & Feature Engineering Module for LogPulse.

Extracts leak-free numerical features across 7 operational categories from
structured OpenStack logs before passing them to Isolation Forest and statistical
detectors:
  1. Severity-based    (error/warning/critical counts and rates)
  2. Frequency-based   (log volume, unique templates, match rate, bag-of-events)
  3. Temporal          (window duration, log rate; LogHub only, 0 on Kalaki)
  4. Performance-based (nova-api latency, HTTP 4xx/5xx, spawn/build durations)
  5. Sequential        (unseen events, unseen transitions, transition diversity)
  6. Component-level   (component errors, distinct components, compute errors)
  7. VM lifecycle      (instance span, network/destroy lifecycle indicators)

Guarantees:
- Identical FeatureExtractor pipeline used for both training and live inference.
- Zero label leakage: never reads file_label, scenario, or source_file as features.
- All learned transformations (vocabulary, bigrams, robust scaling baselines) are
  fitted strictly on normal training windows.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

START, END = "<start>", "<end>"

FEATURE_CATALOG: list[dict[str, Any]] = [
    {"name": "log_volume", "category": "Frequency", "unit": "records", "kalaki": True, "loghub": True,
     "description": "Total structured log records observed in the window/sequence."},
    {"name": "unique_event_count", "category": "Frequency", "unit": "templates", "kalaki": True, "loghub": True,
     "description": "Distinct AIT event template IDs observed in the window."},
    {"name": "template_match_rate", "category": "Frequency", "unit": "ratio", "kalaki": True, "loghub": True,
     "description": "Share of records in the window matching one of the 92 AIT templates."},
    {"name": "max_template_freq", "category": "Frequency", "unit": "count", "kalaki": True, "loghub": True,
     "description": "Highest occurrence count of any single event template in the window."},
    {"name": "error_count", "category": "Severity", "unit": "records", "kalaki": True, "loghub": True,
     "description": "Count of ERROR and CRITICAL records."},
    {"name": "warning_count", "category": "Severity", "unit": "records", "kalaki": True, "loghub": True,
     "description": "Count of WARNING records."},
    {"name": "critical_count", "category": "Severity", "unit": "records", "kalaki": True, "loghub": True,
     "description": "Count of CRITICAL records."},
    {"name": "error_rate", "category": "Severity", "unit": "ratio", "kalaki": True, "loghub": True,
     "description": "Fraction of window records with ERROR or CRITICAL severity."},
    {"name": "warning_rate", "category": "Severity", "unit": "ratio", "kalaki": True, "loghub": True,
     "description": "Fraction of window records with WARNING severity."},
    {"name": "component_error_count", "category": "Component", "unit": "records", "kalaki": True, "loghub": True,
     "description": "Total ERROR/CRITICAL records emitted across components."},
    {"name": "distinct_components", "category": "Component", "unit": "components", "kalaki": True, "loghub": True,
     "description": "Number of distinct OpenStack Python logger components active."},
    {"name": "distinct_error_components", "category": "Component", "unit": "components", "kalaki": True, "loghub": True,
     "description": "Number of distinct components emitting ERROR/CRITICAL logs."},
    {"name": "compute_error_count", "category": "Component", "unit": "records", "kalaki": True, "loghub": True,
     "description": "ERROR/CRITICAL records from nova.compute or nova.virt components."},
    {"name": "api_latency_median_ms", "category": "Performance", "unit": "ms", "kalaki": False, "loghub": True,
     "description": "Median nova-api HTTP response time in milliseconds (LogHub only)."},
    {"name": "api_latency_p95_ms", "category": "Performance", "unit": "ms", "kalaki": False, "loghub": True,
     "description": "95th percentile nova-api response time in milliseconds (LogHub only)."},
    {"name": "api_error_status_count", "category": "Performance", "unit": "requests", "kalaki": False, "loghub": True,
     "description": "Count of nova-api HTTP 4xx/5xx responses (LogHub only)."},
    {"name": "spawn_seconds_mean", "category": "Performance", "unit": "seconds", "kalaki": True, "loghub": True,
     "description": "Mean hypervisor VM spawn duration reported by Nova."},
    {"name": "build_seconds_mean", "category": "Performance", "unit": "seconds", "kalaki": True, "loghub": True,
     "description": "Mean VM build duration reported by Nova."},
    {"name": "window_duration_s", "category": "Temporal", "unit": "seconds", "kalaki": False, "loghub": True,
     "description": "Elapsed seconds between first and last timestamped record (LogHub only)."},
    {"name": "records_per_second", "category": "Temporal", "unit": "rec/s", "kalaki": False, "loghub": True,
     "description": "Log throughput within the window (LogHub only)."},
    {"name": "unique_transition_count", "category": "Sequential", "unit": "bigrams", "kalaki": True, "loghub": True,
     "description": "Distinct consecutive event transitions (E_a -> E_b) in the window."},
    {"name": "repeat_transition_ratio", "category": "Sequential", "unit": "ratio", "kalaki": True, "loghub": True,
     "description": "Share of transitions that repeat an already-seen step in the window."},
    {"name": "vm_event_span", "category": "VM Lifecycle", "unit": "instances", "kalaki": True, "loghub": True,
     "description": "Distinct VM instance UUIDs observed in the window."},
    {"name": "has_network_event", "category": "VM Lifecycle", "unit": "binary", "kalaki": True, "loghub": True,
     "description": "1 if network/VIF allocation or deallocation templates appear, else 0."},
    {"name": "has_destroy_event", "category": "VM Lifecycle", "unit": "binary", "kalaki": True, "loghub": True,
     "description": "1 if VM destroy/delete/terminate messages appear, else 0."},
    {"name": "unseen_event_count", "category": "Sequential", "unit": "events", "kalaki": True, "loghub": True,
     "description": "Count of events whose template ID was never seen in normal training."},
    {"name": "unseen_transition_count", "category": "Sequential", "unit": "transitions", "kalaki": True, "loghub": True,
     "description": "Count of consecutive transitions never seen in normal training."},
]

CORE_FEATURE_NAMES: list[str] = [f["name"] for f in FEATURE_CATALOG[:-2]]
ALL_NUMERIC_NAMES: list[str] = [f["name"] for f in FEATURE_CATALOG]


def bigrams(seq: list[int]) -> list[tuple[Any, Any]]:
    s = [START] + list(seq) + [END]
    return list(zip(s[:-1], s[1:]))


def extract_raw_window_features(
    records: pd.DataFrame,
    vocab_set: set[int] | None = None,
    bigram_set: set[tuple[Any, Any]] | None = None,
) -> dict[str, Any]:
    """
    Extract all 7 categories of numerical features from a DataFrame of observed records.
    Never reads file_label, scenario, or source_file.
    """
    n = len(records)
    if n == 0:
        raise ValueError("Cannot extract features from an empty record window.")

    levels = records["level"].astype(str)
    is_err = levels.isin(["ERROR", "CRITICAL"])
    is_warn = levels == "WARNING"
    is_crit = levels == "CRITICAL"
    err_cnt = int(is_err.sum())
    warn_cnt = int(is_warn.sum())
    crit_cnt = int(is_crit.sum())

    comps = records["component"].astype(str)
    distinct_comps = int(comps.nunique())
    distinct_err_comps = int(comps[is_err].nunique()) if err_cnt else 0
    compute_err = int((is_err & comps.str.contains("compute|virt", case=False, regex=True)).sum())

    events = [int(e) for e in records["event_id"].fillna(0).tolist()]
    ev_counts = Counter(events)
    adj_bgs = list(zip(events[:-1], events[1:]))
    unique_adj_bgs = set(adj_bgs)
    bgs = bigrams(events)

    if "api_latency_s" in records.columns and records["api_latency_s"].notna().any():
        lat_ms = records["api_latency_s"].dropna().astype(float) * 1000.0
        lat_med = float(lat_ms.median())
        lat_p95 = float(lat_ms.quantile(0.95))
    else:
        lat_med = 0.0
        lat_p95 = 0.0

    if "api_status" in records.columns and records["api_status"].notna().any():
        st_vals = pd.to_numeric(records["api_status"], errors="coerce").dropna()
        api_err_cnt = int((st_vals >= 400).sum())
    else:
        api_err_cnt = 0

    spawn_mean = float(records["spawn_seconds"].dropna().astype(float).mean()) if (
        "spawn_seconds" in records.columns and records["spawn_seconds"].notna().any()
    ) else 0.0
    build_mean = float(records["build_seconds"].dropna().astype(float).mean()) if (
        "build_seconds" in records.columns and records["build_seconds"].notna().any()
    ) else 0.0

    if "timestamp" in records.columns and records["timestamp"].notna().sum() > 1:
        ts = pd.to_datetime(records["timestamp"].dropna(), errors="coerce").dropna()
        dur_s = float((ts.max() - ts.min()).total_seconds()) if len(ts) > 1 else 0.0
        rec_per_s = float(n / max(dur_s, 1.0)) if dur_s > 0 else float(n)
    else:
        dur_s = 0.0
        rec_per_s = 0.0

    inst_series = records["instance_id"].fillna("").astype(str) if "instance_id" in records.columns else pd.Series([], dtype=str)
    vm_span = int(inst_series[inst_series != ""].nunique())

    content_lower = records["content"].astype(str).str.lower()
    has_net = int(content_lower.str.contains("network|vif|dhcp|virtualinterface", regex=True).any())
    has_dest = int(content_lower.str.contains("destroy|terminat|undefine|deleted", regex=True).any())

    unseen_ev = sorted({e for e in events if e not in vocab_set}) if vocab_set is not None else []
    unseen_bg = [b for b in bgs if b not in bigram_set] if bigram_set is not None else []

    numeric = {
        "log_volume": float(n),
        "unique_event_count": float(len(ev_counts)),
        "template_match_rate": float(sum(1 for e in events if e > 0) / n),
        "max_template_freq": float(max(ev_counts.values())),
        "error_count": float(err_cnt),
        "warning_count": float(warn_cnt),
        "critical_count": float(crit_cnt),
        "error_rate": float(err_cnt / n),
        "warning_rate": float(warn_cnt / n),
        "component_error_count": float(err_cnt),
        "distinct_components": float(distinct_comps),
        "distinct_error_components": float(distinct_err_comps),
        "compute_error_count": float(compute_err),
        "api_latency_median_ms": lat_med,
        "api_latency_p95_ms": lat_p95,
        "api_error_status_count": float(api_err_cnt),
        "spawn_seconds_mean": spawn_mean,
        "build_seconds_mean": build_mean,
        "window_duration_s": dur_s,
        "records_per_second": rec_per_s,
        "unique_transition_count": float(len(unique_adj_bgs)),
        "repeat_transition_ratio": float(1.0 - len(unique_adj_bgs) / max(len(adj_bgs), 1)) if adj_bgs else 0.0,
        "vm_event_span": float(vm_span),
        "has_network_event": float(has_net),
        "has_destroy_event": float(has_dest),
        "unseen_event_count": float(sum(1 for e in events if e not in vocab_set)) if vocab_set is not None else 0.0,
        "unseen_transition_count": float(len(unseen_bg)),
    }
    return {
        "numeric": numeric,
        "events": events,
        "event_counts": ev_counts,
        "unseen_events": unseen_ev,
        "unseen_transitions": unseen_bg,
    }


class FeatureExtractor:
    """
    Stateful, leak-free feature engineering pipeline shared by training & live inference.
    Learns normal vocabulary, normal transitions, and robust scaling statistics
    strictly from normal training windows.
    """

    def __init__(self):
        self.vocab: list[int] = []
        self.vocab_set: set[int] = set()
        self.idx: dict[int, int] = {}
        self.bigrams: set[tuple[Any, Any]] = set()
        self.core_med: np.ndarray = np.array([])
        self.core_scale: np.ndarray = np.array([])
        self.fitted: bool = False

    def fit(self, train_windows: list[dict[str, Any]]) -> "FeatureExtractor":
        if len(train_windows) < 5:
            raise ValueError("Need at least 5 normal training windows to fit FeatureExtractor.")

        seqs = [[int(e) for e in w["records"]["event_id"].fillna(0).tolist()] for w in train_windows]
        self.vocab = sorted({e for s in seqs for e in s})
        self.vocab_set = set(self.vocab)
        self.idx = {e: i for i, e in enumerate(self.vocab)}
        self.bigrams = {b for s in seqs for b in bigrams(s)}

        X_core, _, _ = self._extract_matrices(train_windows)
        self.core_med = np.median(X_core, axis=0)
        abs_dev = np.abs(X_core - self.core_med)
        self.core_scale = np.maximum(1.4826 * np.median(abs_dev, axis=0), 1e-3)
        self.fitted = True
        return self

    def _extract_matrices(self, windows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        n_win = len(windows)
        X_core = np.zeros((n_win, len(CORE_FEATURE_NAMES)), dtype=float)
        X_cnt = np.zeros((n_win, len(self.vocab)), dtype=float)
        feats: list[dict[str, Any]] = []
        for i, w in enumerate(windows):
            f = extract_raw_window_features(w["records"], vocab_set=self.vocab_set, bigram_set=self.bigrams)
            feats.append(f)
            for j, name in enumerate(CORE_FEATURE_NAMES):
                X_core[i, j] = f["numeric"][name]
            for ev, c in f["event_counts"].items():
                if ev in self.idx:
                    X_cnt[i, self.idx[ev]] = c
        return X_core, X_cnt, feats

    def transform_windows(self, windows: list[dict[str, Any]]) -> dict[str, Any]:
        """
        Transform windows into:
        - X_core: raw core numerical features (25 features)
        - X_core_scaled: robust MAD-scaled core features (fitted on normal train only)
        - X_cnt: normal-vocabulary template counts
        - X_if: combined feature matrix passed to Isolation Forest
        - features: full per-window feature dictionaries
        """
        if not self.fitted:
            raise RuntimeError("FeatureExtractor must be fitted on normal training windows first.")
        X_core, X_cnt, feats = self._extract_matrices(windows)
        X_core_scaled = (X_core - self.core_med) / self.core_scale
        X_if = np.hstack([X_core_scaled, X_cnt])
        return {
            "X_core": X_core,
            "X_core_scaled": X_core_scaled,
            "X_cnt": X_cnt,
            "X_if": X_if,
            "features": feats,
            "if_feature_names": CORE_FEATURE_NAMES + [f"tmpl_E{e}" for e in self.vocab],
        }

    def transform_records(self, records_df: pd.DataFrame, window_id: str = "live_window") -> dict[str, Any]:
        """Transform a single DataFrame of currently observed records for real-time inference."""
        return self.transform_windows([{"window_id": window_id, "records": records_df}])
