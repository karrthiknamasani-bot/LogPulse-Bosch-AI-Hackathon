"""
Stage 3: Discover key events and metrics (only metrics that really exist in the logs).

Input : outputs/structured_logs.csv
Output: outputs/metrics.json, outputs/event_frequency.csv, outputs/sequences.csv,
        outputs/timeline_loghub.csv, outputs/charts/*.png
Run   : python main.py --stage metrics
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from utils.config import CHARTS, OUT, dataset_paths, get_logger
from utils.sequences import build_sequences, load_ait_sequences, separability

log = get_logger("AnalysisAgent")
RED, BLUE, GREY = "#E20015", "#007BC0", "#9E9E9E"


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(CHARTS / name, dpi=120)
    plt.close(fig)


class AnalysisAgent:
    def run(self, df=None):
        if df is None:
            df = pd.read_csv(OUT / "structured_logs.csv", parse_dates=["timestamp"], low_memory=False)
            df["instance_id"] = df["instance_id"].fillna("")
            df["file_label"] = df["file_label"].fillna("")
        m = {"datasets": {}}

        # ---- event frequency table --------------------------------------------------------
        ef = (df.groupby(["dataset", "event_id", "event_template"], dropna=False)
                .agg(count=("content", "size"),
                     count_normal=("file_label", lambda s: int((s == "Normal").sum())),
                     count_anomaly=("file_label", lambda s: int((s == "Anomaly").sum())),
                     levels=("level", lambda s: ",".join(sorted(s.unique()))))
                .reset_index())
        ef["event_template"] = ef["event_template"].fillna("").replace("", "(no AIT template matched)")
        ef["share"] = (ef["count"] / ef.groupby("dataset")["count"].transform("sum")).round(5)
        ef["rare"] = ef["count"] <= 5
        ef["only_in_abnormal"] = (ef["count_normal"] == 0) & (ef["count_anomaly"] > 0)
        ef = ef.sort_values(["dataset", "count"], ascending=[True, False])
        ef.to_csv(OUT / "event_frequency.csv", index=False)

        # ---- per dataset metrics ------------------------------------------------------------
        for ds, g in df.groupby("dataset"):
            e = ef[ef["dataset"] == ds]
            lab = g["file_label"].replace("", "unlabelled")
            err = g["level"].isin(["ERROR", "CRITICAL"])
            warn = g["level"] == "WARNING"
            dm = {
                "total_records": int(len(g)),
                "level_distribution": g["level"].value_counts().to_dict(),
                "records_by_label": lab.value_counts().to_dict(),
                "records_by_scenario": g["scenario"].value_counts().to_dict(),
                "distinct_event_types": int(e.shape[0]),
                "top10_events": e.head(10)[["event_id", "event_template", "count"]].to_dict("records"),
                "rare_event_types": e[e["rare"]][["event_id", "event_template", "count"]].head(15).to_dict("records"),
                "event_types_only_in_abnormal": e[e["only_in_abnormal"]][["event_id", "event_template",
                                                                          "count_anomaly"]].to_dict("records"),
                "errors_per_1000_records_by_label": (err.groupby(lab).mean() * 1000).round(2).to_dict(),
                "warnings_per_1000_records_by_label": (warn.groupby(lab).mean() * 1000).round(2).to_dict(),
                "errors_per_1000_records_by_scenario": (err.groupby(g["scenario"]).mean() * 1000).round(2).to_dict(),
                "top_error_messages": g[err]["event_template"].replace("", "(no AIT template matched)")
                .value_counts().head(8).to_dict(),
            }
            if g["api_latency_s"].notna().any():
                a = g["api_latency_s"].dropna()
                dm["api"] = {"requests": int(len(a)), "latency_s_median": round(a.median(), 4),
                             "latency_s_p95": round(a.quantile(.95), 4), "latency_s_max": round(a.max(), 4),
                             "status_codes": g["api_status"].dropna().astype(int).value_counts().to_dict()}
            for c in ("spawn_seconds", "build_seconds"):
                if g[c].notna().any():
                    dm[c] = g.groupby(lab)[c].describe()[["count", "mean", "50%", "max"]].round(2).to_dict("index")
            if g["timestamp"].notna().any():
                t = g.set_index("timestamp").groupby([pd.Grouper(freq="1min"), "level"]).size().unstack(fill_value=0)
                t.to_csv(OUT / f"timeline_{ds}.csv")
                dm["time_range"] = [str(g["timestamp"].min()), str(g["timestamp"].max())]
                dm["records_per_minute_mean"] = round(t.sum(axis=1).mean(), 2)
            else:
                dm["time_range"] = "not available (this OpenStack version has no timestamps)"
            m["datasets"][ds] = dm

        # ---- sequences (one per VM instance) -------------------------------------------------
        seq = build_sequences(df)
        seq.to_csv(OUT / "sequences.csv", index=False)
        sm = {}
        for ds, s in seq.groupby("dataset"):
            sm[ds] = {"sequences": int(len(s)), "by_label": s["label"].replace("", "unlabelled").value_counts().to_dict(),
                      "by_scenario": s["scenario"].value_counts().to_dict(),
                      "length_by_label": s.groupby("label")["length"].describe()[["mean", "min", "50%", "max"]]
                      .round(1).to_dict("index")}
            lab = s[s["label"] != ""]
            if lab["label"].nunique() == 2:
                sm[ds]["separability"] = separability(lab[lab.label == "Normal"]["events"],
                                                      lab[lab.label == "Anomaly"]["events"])
        m["sequences"] = sm

        # ---- validation against AIT preprocessed files ----------------------------------------
        p = dataset_paths()
        val = {}
        for name, folder in (("kalaki", p["ait_kalaki_seq"]), ("loghub", p["ait_loghub_seq"])):
            if folder and folder.exists():
                a = load_ait_sequences(folder)
                normal = [x[1] for x in a.get("openstack_train", []) + a.get("openstack_test_normal", [])]
                abn = [x[1] for x in a.get("openstack_test_abnormal", [])]
                val[name] = {"ait_normal_sequences": len(normal), "ait_abnormal_sequences": len(abn),
                             "ait_separability": separability(normal, abn)}
                if name in sm:
                    val[name]["our_sequences_by_label"] = sm[name]["by_label"]
        m["ait_validation"] = val
        with open(OUT / "metrics.json", "w") as f:
            json.dump(m, f, indent=2, default=str)

        self.charts(df, ef, seq)
        log.info(f"metrics.json, event_frequency.csv, sequences.csv ({len(seq):,} sequences) and charts written")
        return m

    def charts(self, df, ef, seq):
        # 1 level distribution
        lv = df.groupby(["dataset", "level"]).size().unstack(fill_value=0)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        lv.plot(kind="bar", ax=ax, logy=True, color=[BLUE, RED, "#FFB300", GREY, "#00884A"][:lv.shape[1]])
        ax.set_title("Log level distribution (log scale)"); ax.set_xlabel(""); ax.set_ylabel("records")
        _save(fig, "level_distribution.png")
        # 2 top 10 templates per dataset
        for ds, e in ef.groupby("dataset"):
            t = e.head(10).iloc[::-1]
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.barh([f"E{i}: {s[:55]}" for i, s in zip(t.event_id, t.event_template)], t["count"], color=BLUE)
            ax.set_title(f"Top 10 event templates - {ds}"); ax.tick_params(axis="y", labelsize=7)
            _save(fig, f"top10_templates_{ds}.png")
        # 3 normal vs abnormal sequences
        s = seq[seq["label"] != ""]
        if len(s):
            c = s.groupby(["dataset", "scenario"]).size()
            fig, ax = plt.subplots(figsize=(7, 3.5))
            c.plot(kind="barh", ax=ax, color=[RED if "normal" not in x[1] else BLUE for x in c.index])
            ax.set_title("Sequences (VM instances) per scenario"); ax.set_xlabel("sequences")
            _save(fig, "normal_vs_abnormal.png")
            fig, ax = plt.subplots(figsize=(7, 3.5))
            for lab, col in (("Normal", BLUE), ("Anomaly", RED)):
                x = s[s.label == lab]["length"]
                if len(x):
                    ax.hist(x, bins=40, alpha=.6, label=lab, color=col)
            ax.set_title("Sequence length: normal vs anomaly"); ax.set_xlabel("events per instance"); ax.legend()
            _save(fig, "sequence_length.png")
        # 4 event frequency distribution
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for ds, e in ef.groupby("dataset"):
            ax.plot(range(1, len(e) + 1), e["count"].values, marker=".", label=ds)
        ax.set_yscale("log"); ax.set_title("Event frequency distribution (rank vs count)")
        ax.set_xlabel("template rank"); ax.set_ylabel("count"); ax.legend()
        _save(fig, "event_frequency.png")
        # 5 timeline (only where timestamps exist)
        for p in OUT.glob("timeline_*.csv"):
            t = pd.read_csv(p, index_col=0, parse_dates=True)
            fig, ax = plt.subplots(figsize=(8, 3.5))
            t.plot(ax=ax, color=[BLUE, RED, "#FFB300", GREY][:t.shape[1]])
            ax.set_title(f"Records per minute - {p.stem.split('_', 1)[1]}"); ax.set_xlabel("")
            _save(fig, f"{p.stem}.png")
