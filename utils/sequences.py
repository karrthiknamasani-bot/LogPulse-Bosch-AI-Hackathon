"""
Group parsed lines into one event sequence per VM instance (the unit OpenStack anomalies are labelled at).
Also validates our sequences against the AIT preprocessed files, and measures how separable a dataset is.
"""
import numpy as np
import pandas as pd


def build_sequences(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["instance_id"] != ""].copy()
    d["_order"] = np.arange(len(d))
    rows = []
    for (ds, inst), g in d.groupby(["dataset", "instance_id"], sort=False):
        g = g.sort_values("_order")
        labels = set(g["file_label"])
        label = "Anomaly" if "Anomaly" in labels else ("Normal" if "Normal" in labels else "")
        sc = g.loc[g["file_label"] == label, "scenario"].iloc[0] if label else g["scenario"].iloc[0]
        ts = g["timestamp"].dropna()
        rows.append({
            "dataset": ds, "seq_id": inst, "label": label, "scenario": sc,
            "events": " ".join(str(int(e)) for e in g["event_id"]),
            "length": len(g),
            "n_error": int((g["level"] == "ERROR").sum()), "n_warning": int((g["level"] == "WARNING").sum()),
            "start_time": ts.min() if len(ts) else pd.NaT, "end_time": ts.max() if len(ts) else pd.NaT,
            "duration_s": (ts.max() - ts.min()).total_seconds() if len(ts) > 1 else np.nan,
            "spawn_seconds": g["spawn_seconds"].max(), "build_seconds": g["build_seconds"].max(),
        })
    return pd.DataFrame(rows)


def load_ait_sequences(folder):
    """AIT format: '<seq_id>,<event ids separated by spaces>' in openstack_train / _test_normal / _test_abnormal."""
    out = {}
    for name in ("openstack_train", "openstack_test_normal", "openstack_test_abnormal"):
        p = folder / name
        if p.exists():
            out[name] = [l.strip().split(",", 1) for l in p.read_text().splitlines() if "," in l]
    return out


def separability(normal_seqs, abnormal_seqs):
    """How many abnormal sequences are exactly identical to some normal sequence (undetectable by sequence methods)."""
    ns = set(normal_seqs)
    same = sum(s in ns for s in abnormal_seqs)
    return {"abnormal_sequences": len(abnormal_seqs), "identical_to_a_normal_sequence": int(same),
            "share_identical": round(same / max(len(abnormal_seqs), 1), 4),
            "max_possible_recall_for_sequence_methods": round(1 - same / max(len(abnormal_seqs), 1), 4)}
