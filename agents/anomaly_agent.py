"""
Agent 2 (Anomaly Detection Agent) - Stage 4.

Input : outputs/sequences.csv, outputs/structured_logs.csv, AIT preprocessed sequences (for comparison runs)
Output: outputs/anomalies.csv, outputs/anomaly_summary.json, outputs/charts/confusion_*.png
Run   : python main.py --stage detect
Evaluations (all MEASURED on held-out data, nothing illustrative):
  kalaki_ours  - our parsed Kalaki sequences, random split of NORMAL sequences into train / test
  kalaki_ait   - AIT's own preprocessed split (comparable to the AIT paper)
  loghub_ait   - AIT's LogHub OpenStack split (shows the dataset problem: abnormal == normal sequences)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models.anomaly_model import METHODS, SequenceAnomalyModel
from utils.config import CHARTS, OUT, SEED, dataset_paths, get_logger
from utils.evaluation import binary_metrics
from utils.sequences import load_ait_sequences

log = get_logger("AnomalyAgent")


def _templates():
    p = dataset_paths()["templates"]
    t = {i + 1: l.rstrip("\n") for i, l in enumerate(open(p, encoding="utf-8"))}
    t[0] = "(no template matched)"
    return t


def _to_list(s):
    return [int(x) if str(x).isdigit() else x for x in str(s).split()]


class AnomalyAgent:
    def __init__(self, train_frac=0.2):
        self.train_frac = train_frac
        self.templates = _templates()

    def _evaluate(self, name, train, test_df):
        model = SequenceAnomalyModel(seed=SEED).fit(train)
        res = pd.DataFrame(model.score(test_df["seq"].tolist(), self.templates))
        out = pd.concat([test_df.drop(columns=["seq"]).reset_index(drop=True), res], axis=1)
        out.insert(0, "evaluation", name)
        y = out["label"] == "Anomaly"
        ev = {"train_normal_sequences": len(train), "test_sequences": int(len(out)),
              "test_normal": int((~y).sum()), "test_anomaly": int(y.sum()),
              "ensemble": binary_metrics(y, out["is_anomaly"]),
              "per_method": {m: binary_metrics(y, out[f"m_{m}"]) for m in METHODS},
              "recall_per_scenario": out[y].groupby("scenario")["is_anomaly"].mean().round(4).to_dict(),
              "severity_counts": out[out["is_anomaly"]]["severity"].value_counts().to_dict(),
              "model": {"normal_vocab_size": len(model.vocab), "normal_length_range": model.len_range,
                        "known_transitions": len(model.bigrams)}}
        self._cm_chart(name, ev["ensemble"]["confusion_matrix"])
        log.info(f"[{name}] P={ev['ensemble']['precision']} R={ev['ensemble']['recall']} "
                 f"F1={ev['ensemble']['f1']} FPR={ev['ensemble']['false_positive_rate']}")
        return out, ev

    def _cm_chart(self, name, cm):
        M = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        ax.imshow(M, cmap="Blues")
        for (i, j), v in np.ndenumerate(M):
            ax.text(j, i, str(v), ha="center", va="center", color="black", fontsize=12)
        ax.set_xticks([0, 1], ["pred Normal", "pred Anomaly"]); ax.set_yticks([0, 1], ["true Normal", "true Anomaly"])
        ax.set_title(f"Confusion matrix - {name}", fontsize=9)
        fig.tight_layout(); fig.savefig(CHARTS / f"confusion_{name}.png", dpi=120); plt.close(fig)

    def _evidence(self, anomalies):
        """Attach real log lines (errors / new events) for each flagged sequence from our parsed data."""
        p = OUT / "structured_logs.csv"
        if not p.exists():
            return anomalies
        logs = pd.read_csv(p, usecols=["dataset", "instance_id", "level", "event_id", "content"], low_memory=False)
        logs = logs[logs["instance_id"].notna()]
        g = logs.groupby("instance_id")
        ev = []
        for r in anomalies.itertuples():
            if not r.is_anomaly or r.seq_id not in g.groups:
                ev.append("")
                continue
            L = g.get_group(r.seq_id)
            unseen = {int(x) for x in str(r.unseen_events).split() if x.isdigit()}
            pick = L[(L["level"].isin(["ERROR", "WARNING"])) | (L["event_id"].isin(unseen))].head(3)
            if pick.empty:
                pick = L.tail(2)
            ev.append(" || ".join(f"{a.level}: {str(a.content)[:160]}" for a in pick.itertuples()))
        anomalies["evidence_log_lines"] = ev
        return anomalies

    def run(self):
        results, summary = [], {"note": "All metrics below are measured on held-out test data. "
                                        "Labels are used only for evaluation, never as model input.",
                                "evaluations": {}}
        # 1) our own Kalaki sequences
        sp = OUT / "sequences.csv"
        if sp.exists():
            seq = pd.read_csv(sp)
            seq = seq[(seq["dataset"] == "kalaki") & seq["label"].isin(["Normal", "Anomaly"])].copy()
            if seq["label"].nunique() == 2:
                seq["seq"] = seq["events"].map(_to_list)
                normal = seq[seq.label == "Normal"].sample(frac=1, random_state=SEED)
                n_train = max(5, int(len(normal) * self.train_frac))
                train = normal.head(n_train)["seq"].tolist()
                test = pd.concat([normal.iloc[n_train:], seq[seq.label == "Anomaly"]])
                test = test[["dataset", "seq_id", "label", "scenario", "length", "seq"]]
                out, ev = self._evaluate("kalaki_ours", train, test)
                results.append(out); summary["evaluations"]["kalaki_ours"] = ev
        # 2) + 3) AIT preprocessed splits
        p = dataset_paths()
        for name, folder in (("kalaki_ait", p["ait_kalaki_seq"]), ("loghub_ait", p["ait_loghub_seq"])):
            if not folder or not folder.exists():
                continue
            a = load_ait_sequences(folder)
            if not a.get("openstack_train"):
                continue
            train = [_to_list(s) for _, s in a["openstack_train"]]
            rows = [(i, "Normal", s) for i, s in a.get("openstack_test_normal", [])] + \
                   [(i, "Anomaly", s) for i, s in a.get("openstack_test_abnormal", [])]
            test = pd.DataFrame({"dataset": name.split("_")[0] + "_ait", "seq_id": [r[0] for r in rows],
                                 "label": [r[1] for r in rows],
                                 "scenario": ["normal" if r[1] == "Normal" else "abnormal" for r in rows],
                                 "length": [len(r[2].split()) for r in rows],
                                 "seq": [_to_list(r[2]) for r in rows]})
            out, ev = self._evaluate(name, train, test)
            results.append(out); summary["evaluations"][name] = ev
        if not results:
            raise RuntimeError("No labelled sequences available - run the ingest and metrics stages first.")
        allres = pd.concat(results, ignore_index=True)
        allres = self._evidence(allres)
        allres.rename(columns={"label": "true_label_eval_only"}).to_csv(OUT / "anomalies.csv", index=False)
        top = allres[(allres["is_anomaly"]) & (allres["evaluation"] == allres["evaluation"].iloc[0])] \
            .sort_values("anomaly_score", ascending=False).head(10)
        summary["top_anomalies"] = top[["evaluation", "seq_id", "anomaly_score", "severity", "reasons"]] \
            .to_dict("records")
        with open(OUT / "anomaly_summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)
        log.info(f"anomalies.csv ({len(allres):,} scored sequences) and anomaly_summary.json written")
        return summary
