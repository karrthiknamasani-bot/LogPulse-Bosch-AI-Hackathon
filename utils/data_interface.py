"""
Shared Phase 1 Data Intelligence Interface for LogPulse.

Provides efficient, cached access to Milestone 1 structured outputs (Parquet/CSV/JSON)
for Phase 2 (Anomaly Engine) and Phase 4 (Website / UI), without redundant parsing.

Design guarantees:
- Loads structured_logs.parquet with PyArrow column projection & dataset filtering.
- Keeps Kalaki and LogHub strictly separated because their available telemetry differs.
- Preserves raw log messages (`content`), `source_file`, `line_no`, `instance_id`, `request_id`.
- Never fabricates missing timestamps (Kalaki) or unavailable CPU/memory host metrics.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from utils.config import OUT, dataset_paths
from utils.sequences import load_ait_sequences, separability

VALID_DATASETS = ("kalaki", "loghub")

DATASET_CAPABILITIES: dict[str, dict[str, Any]] = {
    "kalaki": {
        "has_timestamps": False,
        "has_pid": False,
        "has_service": False,
        "has_api_latency": False,
        "has_spawn_seconds": True,
        "has_build_seconds": True,
        "has_separable_anomalies": True,
        "notes": "3 failure scenarios (dhcp_off, undefine_vm_after_create, destroy_vm_immediately_after_create); no timestamps.",
    },
    "loghub": {
        "has_timestamps": True,
        "has_pid": True,
        "has_service": True,
        "has_api_latency": True,
        "has_spawn_seconds": True,
        "has_build_seconds": True,
        "has_separable_anomalies": False,
        "notes": "Timestamped multi-day OpenStack logs with nova-api latencies; 195/198 abnormal AIT sequences match normal ones.",
    },
}


def _parquet_path() -> Path:
    p = OUT / "structured_logs.parquet"
    if p.exists():
        return p
    alt = OUT.parent / "colab_outputs" / "structured_logs.parquet"
    if alt.exists():
        return alt
    raise FileNotFoundError("structured_logs.parquet not found in outputs/ or colab_outputs/.")


def _read_json(name: str) -> dict[str, Any]:
    p = OUT / name
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def load_overview() -> dict[str, Any]:
    """Return cached dataset_overview.json."""
    return _read_json("dataset_overview.json")


@lru_cache(maxsize=4)
def load_parsing_summary() -> dict[str, Any]:
    """Return cached parsing_summary.json."""
    return _read_json("parsing_summary.json")


@lru_cache(maxsize=4)
def load_metrics() -> dict[str, Any]:
    """Return cached metrics.json."""
    return _read_json("metrics.json")


@lru_cache(maxsize=4)
def load_anomaly_summary() -> dict[str, Any]:
    """Return cached anomaly_summary.json (for Phase 2/4 handover)."""
    return _read_json("anomaly_summary.json")


@lru_cache(maxsize=4)
def _cached_event_frequency() -> pd.DataFrame:
    p = OUT / "event_frequency.csv"
    return pd.read_csv(p, low_memory=False) if p.exists() else pd.DataFrame()


@lru_cache(maxsize=4)
def _cached_sequences() -> pd.DataFrame:
    p = OUT / "sequences.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, low_memory=False)
    for col in ("start_time", "end_time"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


@lru_cache(maxsize=4)
def _cached_timeline(dataset: str = "loghub") -> pd.DataFrame:
    p = OUT / f"timeline_{dataset}.csv"
    return pd.read_csv(p, index_col=0, parse_dates=True) if p.exists() else pd.DataFrame()


def load_structured_logs(
    dataset: str | None = None,
    columns: Iterable[str] | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """
    Efficiently load structured logs from Parquet using PyArrow column projection
    and dataset pushdown filtering.
    """
    if dataset is not None and dataset not in VALID_DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Expected one of {VALID_DATASETS}.")

    pq_path = _parquet_path()
    cols = list(columns) if columns is not None else None
    filters = [("dataset", "==", dataset)] if dataset is not None else None
    df = pd.read_parquet(pq_path, columns=cols, filters=filters)

    # Normalize string IDs so missing values are consistent across callers
    for str_col in ("instance_id", "request_id", "file_label", "service", "pid", "event_template"):
        if str_col in df.columns:
            df[str_col] = df[str_col].fillna("")

    if limit is not None:
        df = df.head(limit)
    return df


def query_logs(
    dataset: str | None = None,
    level: str | Iterable[str] | None = None,
    scenario: str | Iterable[str] | None = None,
    file_label: str | Iterable[str] | None = None,
    component: str | None = None,
    instance_id: str | None = None,
    request_id: str | None = None,
    event_id: int | None = None,
    search: str | None = None,
    columns: Iterable[str] | None = None,
    limit: int = 1000,
) -> pd.DataFrame:
    """Query structured logs with common filters while preserving raw evidence fields."""
    df = load_structured_logs(dataset=dataset, columns=columns)

    if level is not None:
        levels = [level] if isinstance(level, str) else list(level)
        df = df[df["level"].isin(levels)]
    if scenario is not None:
        scenarios = [scenario] if isinstance(scenario, str) else list(scenario)
        df = df[df["scenario"].isin(scenarios)]
    if file_label is not None:
        labels = [file_label] if isinstance(file_label, str) else list(file_label)
        df = df[df["file_label"].isin(labels)]
    if component:
        df = df[df["component"].str.contains(component, case=False, na=False, regex=False)]
    if instance_id:
        df = df[df["instance_id"] == instance_id]
    if request_id:
        df = df[df["request_id"] == request_id]
    if event_id is not None:
        df = df[df["event_id"] == int(event_id)]
    if search:
        df = df[df["content"].str.contains(search, case=False, na=False, regex=False)]

    return df.head(limit).copy() if limit is not None else df.copy()


def get_component_summary(dataset: str | None = None) -> pd.DataFrame:
    """Return component-level record, error, and warning counts."""
    df = load_structured_logs(dataset=dataset, columns=["dataset", "component", "level", "content"])
    summary = (
        df.groupby(["dataset", "component"], as_index=False)
        .agg(
            records=("content", "size"),
            errors=("level", lambda s: int(s.isin(["ERROR", "CRITICAL"]).sum())),
            warnings=("level", lambda s: int((s == "WARNING").sum())),
        )
        .sort_values(["dataset", "records"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return summary


def get_event_summary(
    dataset: str | None = None,
    only_in_abnormal: bool = False,
    rare_only: bool = False,
) -> pd.DataFrame:
    """Return event template frequencies, optionally filtered by dataset or abnormal-only/rare flags."""
    ef = _cached_event_frequency().copy()
    if ef.empty:
        return ef
    if dataset is not None:
        if dataset not in VALID_DATASETS:
            raise ValueError(f"Unknown dataset '{dataset}'. Expected one of {VALID_DATASETS}.")
        ef = ef[ef["dataset"] == dataset]
    if only_in_abnormal:
        ef = ef[ef["only_in_abnormal"].astype(bool)]
    if rare_only:
        ef = ef[ef["rare"].astype(bool)]
    return ef.reset_index(drop=True)


def get_dataset_metrics(dataset: str) -> dict[str, Any]:
    """Return dataset-specific metrics and capability metadata (never mixes Kalaki & LogHub)."""
    if dataset not in VALID_DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Expected one of {VALID_DATASETS}.")
    m = load_metrics()
    ds_metrics = dict(m.get("datasets", {}).get(dataset, {}))
    ds_metrics["capabilities"] = DATASET_CAPABILITIES[dataset]
    return ds_metrics


def get_api_latency_metrics(dataset: str = "loghub") -> dict[str, Any]:
    """Compute API latency percentiles (ms) dynamically from Parquet when supported."""
    if not DATASET_CAPABILITIES.get(dataset, {}).get("has_api_latency", False):
        return {"available": False, "reason": f"Dataset '{dataset}' does not contain nova-api latency records."}
    df = load_structured_logs(dataset=dataset, columns=["api_latency_s", "api_status"])
    api = df[df["api_latency_s"].notna()].copy()
    ms = api["api_latency_s"] * 1000.0
    return {
        "available": True,
        "requests": int(len(ms)),
        "min_ms": round(float(ms.min()), 2),
        "mean_ms": round(float(ms.mean()), 2),
        "median_ms": round(float(ms.median()), 2),
        "p95_ms": round(float(ms.quantile(0.95)), 2),
        "p99_ms": round(float(ms.quantile(0.99)), 2),
        "max_ms": round(float(ms.max()), 2),
        "status_codes": api["api_status"].dropna().astype(int).value_counts().to_dict(),
    }


def get_vm_sequences(
    dataset: str | None = None,
    label: str | None = None,
    scenario: str | None = None,
) -> pd.DataFrame:
    """Return VM-instance sequences from outputs/sequences.csv with optional filters."""
    seq = _cached_sequences().copy()
    if seq.empty:
        return seq
    if dataset is not None:
        if dataset not in VALID_DATASETS:
            raise ValueError(f"Unknown dataset '{dataset}'. Expected one of {VALID_DATASETS}.")
        seq = seq[seq["dataset"] == dataset]
    if label is not None:
        seq = seq[seq["label"] == label]
    if scenario is not None:
        seq = seq[seq["scenario"] == scenario]
    return seq.reset_index(drop=True)


def get_vm_logs(instance_id: str, dataset: str | None = None) -> pd.DataFrame:
    """Return all structured log records for a single VM instance in documented order."""
    cols = [
        "dataset", "source_file", "line_no", "timestamp", "level", "component",
        "request_id", "instance_id", "event_id", "event_template", "content",
    ]
    df = query_logs(dataset=dataset, instance_id=instance_id, columns=cols, limit=None)
    if not df.empty and df["timestamp"].notna().any():
        df = df.sort_values(["timestamp", "line_no"], kind="stable")
    elif not df.empty:
        df = df.sort_values(["source_file", "line_no"], kind="stable")
    return df.reset_index(drop=True)


def get_timeline(dataset: str = "loghub") -> pd.DataFrame:
    """Return 1-minute timeline for timestamped datasets; empty DataFrame for Kalaki."""
    if not DATASET_CAPABILITIES.get(dataset, {}).get("has_timestamps", False):
        return pd.DataFrame()
    return _cached_timeline(dataset).copy()


def validate_phase1_foundation() -> dict[str, Any]:
    """
    Dynamically compute and validate all Milestone 1 Phase 1 metrics from actual files.
    Never hardcodes output values.
    """
    df = load_structured_logs(columns=["dataset", "file_label", "level", "event_id", "api_latency_s"])
    seq = get_vm_sequences()
    ef_kalaki_abn = get_event_summary(dataset="kalaki", only_in_abnormal=True)
    api = get_api_latency_metrics("loghub")

    k_df = df[df["dataset"] == "kalaki"]
    k_norm = k_df[k_df["file_label"] == "Normal"]
    k_anom = k_df[k_df["file_label"] == "Anomaly"]
    k_err_norm = float(k_norm["level"].isin(["ERROR", "CRITICAL"]).mean() * 1000.0)
    k_err_anom = float(k_anom["level"].isin(["ERROR", "CRITICAL"]).mean() * 1000.0)
    err_ratio = round(k_err_anom / max(k_err_norm, 1e-9), 1)

    p = dataset_paths()
    ait_l = load_ait_sequences(p["ait_loghub_seq"])
    sep_l = separability(
        [x[1] for x in ait_l.get("openstack_train", []) + ait_l.get("openstack_test_normal", [])],
        [x[1] for x in ait_l.get("openstack_test_abnormal", [])],
    )

    computed = {
        "structured_records": int(len(df)),
        "kalaki_records": int((df["dataset"] == "kalaki").sum()),
        "loghub_records": int((df["dataset"] == "loghub").sum()),
        "vm_sequences": int(len(seq)),
        "normal_sequences": int((seq["label"] == "Normal").sum()),
        "abnormal_sequences": int((seq["label"] == "Anomaly").sum()),
        "template_match_rate": round(float((df["event_id"] > 0).mean()), 4),
        "kalaki_abnormal_only_events": int(len(ef_kalaki_abn)),
        "kalaki_err_per_1k_normal": round(k_err_norm, 2),
        "kalaki_err_per_1k_anomaly": round(k_err_anom, 2),
        "kalaki_err_ratio": err_ratio,
        "loghub_api_requests": api["requests"],
        "loghub_api_median_ms": api["median_ms"],
        "loghub_api_p95_ms": api["p95_ms"],
        "loghub_ait_identical_abnormal": sep_l["identical_to_a_normal_sequence"],
        "loghub_ait_total_abnormal": sep_l["abnormal_sequences"],
    }

    checks = {
        "structured_records == 338280": computed["structured_records"] == 338280,
        "vm_sequences == 7665": computed["vm_sequences"] == 7665,
        "template_match_rate ~ 95.4%": round(computed["template_match_rate"] * 100, 1) == 95.4,
        "kalaki_abnormal_only_events == 28": computed["kalaki_abnormal_only_events"] == 28,
        "kalaki_err_ratio ~ 120.3x": 120.0 <= computed["kalaki_err_ratio"] <= 120.6,
        "loghub_api_requests == 98733": computed["loghub_api_requests"] == 98733,
        "loghub_api_median_ms == 259.58": computed["loghub_api_median_ms"] == 259.58,
        "loghub_api_p95_ms == 381.82": computed["loghub_api_p95_ms"] == 381.82,
        "loghub_ait_identical == 195/198": (
            computed["loghub_ait_identical_abnormal"] == 195
            and computed["loghub_ait_total_abnormal"] == 198
        ),
    }
    return {"computed": computed, "checks": checks, "all_passed": all(checks.values())}
