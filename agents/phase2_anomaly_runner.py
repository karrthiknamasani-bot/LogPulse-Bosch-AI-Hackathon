"""
Phase 2 Runner: Train, validate, compare, and persist Hybrid Anomaly Detection Engines
for Kalaki (VM-sequence windows) and LogHub (rolling 5-min time windows + VM sequences).

Run: python -m agents.phase2_anomaly_runner
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from models.feature_engineering import CORE_FEATURE_NAMES, FEATURE_CATALOG
from models.hybrid_anomaly_engine import (
    DETECTORS,
    SCORE_SEMANTICS,
    HybridAnomalyDetector,
    _records_to_windows_from_sequences,
    build_rolling_time_windows,
    evaluate_detector_suite,
    save_engine,
)
from utils.config import OUT, SEED, dataset_paths, get_logger
from utils.data_interface import get_vm_sequences, load_structured_logs

log = get_logger("Phase2Runner")
MODELS_DIR = OUT / "models"


def _load_templates() -> dict[int, str]:
    p = dataset_paths()["templates"]
    t = {i + 1: ln.rstrip("\n") for i, ln in enumerate(open(p, encoding="utf-8"))}
    t[0] = "(no template matched)"
    return t


def _split_normal_train_val_test(normal_windows: list[dict[str, Any]], seed: int = SEED, shuffle: bool = True):
    """Split normal windows into 60% train, 20% validation, 20% test."""
    n = len(normal_windows)
    idx = np.arange(n)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
    n_train = int(0.6 * n)
    n_val = int(0.2 * n)
    train = [normal_windows[i] for i in idx[:n_train]]
    val = [normal_windows[i] for i in idx[n_train:n_train + n_val]]
    test_norm = [normal_windows[i] for i in idx[n_train + n_val:]]
    return train, val, test_norm


def _comparison_rows(eval_name: str, res: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name, m in [("hybrid", res["hybrid"])] + [(d, res["per_detector"][d]) for d in DETECTORS]:
        rows.append({
            "evaluation": eval_name,
            "detector": name,
            "test_windows": res["test_windows"],
            "test_normal": res["test_normal"],
            "test_anomaly": res["test_anomaly"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "pr_auc": m["pr_auc"],
            "false_positive_rate": m["false_positive_rate"],
            "tp": m["confusion_matrix"]["tp"],
            "fp": m["confusion_matrix"]["fp"],
            "fn": m["confusion_matrix"]["fn"],
            "tn": m["confusion_matrix"]["tn"],
            "inference_latency_ms": m.get("inference_latency_ms", res["inference_latency_total_ms"]),
        })
    return rows


def run_phase2() -> dict[str, Any]:
    t_start = time.perf_counter()
    templates = _load_templates()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1) KALAKI (Group-aware by VM instance_id; no timestamps)
    # ------------------------------------------------------------------
    log.info("Loading Kalaki structured logs & VM sequences from Parquet...")
    k_df = load_structured_logs(dataset="kalaki")
    k_seq = get_vm_sequences(dataset="kalaki")
    k_windows = _records_to_windows_from_sequences(k_df, k_seq)

    k_norm = [w for w in k_windows if w["label"] == "Normal"]
    k_anom = [w for w in k_windows if w["label"] == "Anomaly"]
    k_train, k_val, k_test_norm = _split_normal_train_val_test(k_norm, seed=SEED, shuffle=True)
    k_test = k_test_norm + k_anom

    k_engine = HybridAnomalyDetector(seed=SEED).fit(k_train, templates=templates)
    k_val_scores = k_engine.score_windows(k_val)
    k_val_fpr = round(float(np.mean([r["alert_decision"] for r in k_val_scores])), 4)
    k_eval = evaluate_detector_suite(k_engine, k_test)
    save_engine(k_engine, MODELS_DIR / "kalaki_hybrid_engine.pkl")
    log.info(
        f"[Kalaki] val_FPR={k_val_fpr} | Hybrid P={k_eval['hybrid']['precision']} "
        f"R={k_eval['hybrid']['recall']} F1={k_eval['hybrid']['f1']} PR-AUC={k_eval['hybrid']['pr_auc']} "
        f"FPR={k_eval['hybrid']['false_positive_rate']} ({k_eval['inference_latency_total_ms']} ms)"
    )

    # Save Kalaki held-out predictions + feature vectors for Phase 4 Detection Engine UI
    k_tr = k_engine.extractor.transform_windows(k_test)
    fv_df = pd.DataFrame(k_tr["X_core"], columns=CORE_FEATURE_NAMES)
    fv_df.insert(0, "window_id", [w["window_id"] for w in k_test])
    fv_df.insert(1, "true_label_eval_only", [w["label"] for w in k_test])
    fv_df["anomaly_score"] = [r["anomaly_score"] for r in k_eval["scored_results"]]
    fv_df["alert_decision"] = [r["alert_decision"] for r in k_eval["scored_results"]]
    fv_df.to_parquet(OUT / "phase2_kalaki_feature_vectors.parquet", index=False)

    # Normal vs Abnormal feature comparison table (Kalaki)
    comp_fe_rows = []
    norm_mask = fv_df["true_label_eval_only"] == "Normal"
    anom_mask = fv_df["true_label_eval_only"] == "Anomaly"
    for fname in CORE_FEATURE_NAMES:
        n_med = float(fv_df.loc[norm_mask, fname].median())
        a_med = float(fv_df.loc[anom_mask, fname].median())
        n_mean = float(fv_df.loc[norm_mask, fname].mean())
        a_mean = float(fv_df.loc[anom_mask, fname].mean())
        ratio = "N/A" if abs(n_mean) < 1e-12 else str(round(a_mean / n_mean, 2))
        comp_fe_rows.append({
            "dataset": "kalaki",
            "feature": fname,
            "normal_median": round(n_med, 4),
            "anomaly_median": round(a_med, 4),
            "normal_mean": round(n_mean, 4),
            "anomaly_mean": round(a_mean, 4),
            "abs_diff": round(a_mean - n_mean, 4),
            "mean_ratio": ratio,
        })
    pd.DataFrame(comp_fe_rows).to_csv(OUT / "phase2_feature_comparison.csv", index=False)
    (OUT / "phase2_feature_catalog.json").write_text(json.dumps(FEATURE_CATALOG, indent=2), encoding="utf-8")

    k_pred_rows = []
    for w, r in zip(k_test, k_eval["scored_results"]):
        k_pred_rows.append({
            "window_id": r["window_id"],
            "true_label_eval_only": w["label"],
            "scenario_eval_only": w["scenario"],
            "anomaly_score": r["anomaly_score"],
            "alert_decision": r["alert_decision"],
            "severity": r["severity"],
            "triggered_detectors": ",".join(r["triggered_detectors"]),
            "score_semantics": SCORE_SEMANTICS,
        })
    pd.DataFrame(k_pred_rows).to_csv(OUT / "phase2_kalaki_predictions.csv", index=False)

    # ------------------------------------------------------------------
    # 2) LOGHUB — Rolling 5-minute Time Windows (Chronological split)
    # ------------------------------------------------------------------
    log.info("Loading LogHub structured logs from Parquet...")
    l_df = load_structured_logs(dataset="loghub")
    l_time_wins = build_rolling_time_windows(l_df, freq="5min")
    lt_norm = [w for w in l_time_wins if w["label"] == "Normal"]
    lt_anom = [w for w in l_time_wins if w["label"] == "Anomaly"]
    lt_train, lt_val, lt_test_norm = _split_normal_train_val_test(lt_norm, seed=SEED, shuffle=False)
    lt_test = lt_test_norm + lt_anom

    # Calibrate statistical thresholds on normal validation windows (lt_val) only
    best_lt_engine, best_lt_fpr = None, 2.0
    for mz, lz, fz in [(4.0, 3.5, 4.0), (5.0, 4.5, 5.0), (6.0, 5.0, 6.0)]:
        cand = HybridAnomalyDetector(mad_z=mz, len_z=lz, freq_z=fz, seed=SEED).fit(lt_train, templates=templates)
        v_scores = cand.score_windows(lt_val)
        v_fpr = float(np.mean([r["alert_decision"] for r in v_scores]))
        if v_fpr < best_lt_fpr:
            best_lt_fpr = v_fpr
            best_lt_engine = cand
    lt_engine = best_lt_engine
    lt_val_fpr = round(best_lt_fpr, 4)
    lt_eval = evaluate_detector_suite(lt_engine, lt_test)
    save_engine(lt_engine, MODELS_DIR / "loghub_timewindow_engine.pkl")

    # Save LogHub 5-min held-out feature vectors & comparison for Feature Explorer
    l_tr = lt_engine.extractor.transform_windows(lt_test)
    l_fv_df = pd.DataFrame(l_tr["X_core"], columns=CORE_FEATURE_NAMES)
    l_fv_df.insert(0, "window_id", [w["window_id"] for w in lt_test])
    l_fv_df.insert(1, "true_label_eval_only", [w["label"] for w in lt_test])
    l_fv_df["anomaly_score"] = [r["anomaly_score"] for r in lt_eval["scored_results"]]
    l_fv_df["alert_decision"] = [r["alert_decision"] for r in lt_eval["scored_results"]]
    l_fv_df.to_parquet(OUT / "phase2_loghub_feature_vectors.parquet", index=False)

    l_comp_rows = []
    ln_mask = l_fv_df["true_label_eval_only"] == "Normal"
    la_mask = l_fv_df["true_label_eval_only"] == "Anomaly"
    for fname in CORE_FEATURE_NAMES:
        n_med = float(l_fv_df.loc[ln_mask, fname].median())
        a_med = float(l_fv_df.loc[la_mask, fname].median())
        n_mean = float(l_fv_df.loc[ln_mask, fname].mean())
        a_mean = float(l_fv_df.loc[la_mask, fname].mean())
        ratio = "N/A" if abs(n_mean) < 1e-12 else str(round(a_mean / n_mean, 2))
        l_comp_rows.append({
            "dataset": "loghub",
            "feature": fname,
            "normal_median": round(n_med, 4),
            "anomaly_median": round(a_med, 4),
            "normal_mean": round(n_mean, 4),
            "anomaly_mean": round(a_mean, 4),
            "abs_diff": round(a_mean - n_mean, 4),
            "mean_ratio": ratio,
        })
    pd.DataFrame(l_comp_rows).to_csv(OUT / "phase2_loghub_feature_comparison.csv", index=False)
    log.info(
        f"[LogHub 5-min] val_FPR={lt_val_fpr} | Hybrid P={lt_eval['hybrid']['precision']} "
        f"R={lt_eval['hybrid']['recall']} F1={lt_eval['hybrid']['f1']} PR-AUC={lt_eval['hybrid']['pr_auc']} "
        f"FPR={lt_eval['hybrid']['false_positive_rate']} ({lt_eval['inference_latency_total_ms']} ms)"
    )

    # ------------------------------------------------------------------
    # 3) LOGHUB — VM Sequences (Chronological split, for honest comparison)
    # ------------------------------------------------------------------
    l_seq = get_vm_sequences(dataset="loghub")
    l_seq_wins = _records_to_windows_from_sequences(l_df, l_seq)
    ls_norm = [w for w in l_seq_wins if w["label"] == "Normal"]
    ls_anom = [w for w in l_seq_wins if w["label"] == "Anomaly"]
    ls_train, ls_val, ls_test_norm = _split_normal_train_val_test(ls_norm, seed=SEED, shuffle=False)
    ls_test = ls_test_norm + ls_anom

    ls_engine = HybridAnomalyDetector(seed=SEED).fit(ls_train, templates=templates)
    ls_val_scores = ls_engine.score_windows(ls_val)
    ls_val_fpr = round(float(np.mean([r["alert_decision"] for r in ls_val_scores])), 4)
    ls_eval = evaluate_detector_suite(ls_engine, ls_test)
    log.info(
        f"[LogHub VM-seq] val_FPR={ls_val_fpr} | Hybrid P={ls_eval['hybrid']['precision']} "
        f"R={ls_eval['hybrid']['recall']} F1={ls_eval['hybrid']['f1']} PR-AUC={ls_eval['hybrid']['pr_auc']}"
    )

    # ------------------------------------------------------------------
    # Model Selection & Export
    # ------------------------------------------------------------------
    comp_rows = (
        _comparison_rows("kalaki_vm_sequences", k_eval)
        + _comparison_rows("loghub_5min_windows", lt_eval)
        + _comparison_rows("loghub_vm_sequences", ls_eval)
    )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT / "phase2_model_comparison.csv", index=False)

    # Select best practical detector on Kalaki based on actual F1 + FPR
    k_candidates = comp_df[comp_df["evaluation"] == "kalaki_vm_sequences"].sort_values(
        ["f1", "false_positive_rate"], ascending=[False, True]
    )
    best_row = k_candidates.iloc[0].to_dict()

    def _strip_scores(ev: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in ev.items() if k != "scored_results"}

    summary = {
        "score_semantics": SCORE_SEMANTICS,
        "selected_practical_model": {
            "evaluation": "kalaki_vm_sequences",
            "detector": best_row["detector"],
            "f1": best_row["f1"],
            "precision": best_row["precision"],
            "recall": best_row["recall"],
            "pr_auc": best_row["pr_auc"],
            "false_positive_rate": best_row["false_positive_rate"],
            "rationale": (
                "Selected based on actual held-out Kalaki F1, recall, and FPR; "
                "LogHub is evaluated separately and suffers from 195/198 identical abnormal sequences."
            ),
        },
        "evaluations": {
            "kalaki_vm_sequences": {
                "train_normal": len(k_train),
                "val_normal": len(k_val),
                "val_fpr": k_val_fpr,
                **_strip_scores(k_eval),
            },
            "loghub_5min_windows": {
                "train_normal": len(lt_train),
                "val_normal": len(lt_val),
                "val_fpr": lt_val_fpr,
                **_strip_scores(lt_eval),
            },
            "loghub_vm_sequences": {
                "train_normal": len(ls_train),
                "val_normal": len(ls_val),
                "val_fpr": ls_val_fpr,
                **_strip_scores(ls_eval),
            },
        },
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
    }
    (OUT / "phase2_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info(f"Phase 2 complete in {summary['runtime_seconds']}s. Artifacts saved to {OUT}.")
    return summary


if __name__ == "__main__":
    run_phase2()
