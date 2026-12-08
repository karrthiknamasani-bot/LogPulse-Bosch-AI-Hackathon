"""Evaluation helpers - labels are used ONLY here, never as model inputs."""
import numpy as np


def binary_metrics(y_true, y_pred):
    y, p = np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    fn, tn = int((y & ~p).sum()), int((~y & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
            "accuracy": round((tp + tn) / max(len(y), 1), 4),
            "false_positive_rate": round(fp / (fp + tn), 4) if fp + tn else None,
            "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}
