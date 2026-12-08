"""
Agent 1 (Log Analysis Agent) - Stage 1 Ingest & Explore + Stage 2 Parse & Structure.

Input : raw OpenStack logs (Kalaki + LogHub) and the AIT template file
Output: outputs/dataset_overview.json, outputs/structured_logs.csv, outputs/parsing_summary.json
Run   : python main.py --stage ingest
"""
import json
from collections import Counter

import pandas as pd

from utils.config import KALAKI_FILES, LOGHUB_FULL_FILES, OUT, dataset_paths, get_logger
from utils.parser import FIELD_DOCS, KALAKI_RE, LOGHUB_RE, TemplateMatcher, parse_file, to_frame

log = get_logger("IngestionAgent")


class IngestionAgent:
    def __init__(self):
        self.paths = dataset_paths()

    def _sources(self):
        p, src = self.paths, []
        if p["kalaki_dir"]:
            for f, (lab, sc) in KALAKI_FILES.items():
                fp = p["kalaki_dir"] / f
                if fp.exists():
                    src.append(("kalaki", fp, lab, sc))
                else:
                    log.warning(f"Kalaki file missing: {fp}")
        else:
            log.warning("Kalaki logs not found - clone https://github.com/ParisaKalaki/openstack-logs.git into data/raw/")
        if p["loghub_full_dir"]:
            for f, (lab, sc) in LOGHUB_FULL_FILES.items():
                src.append(("loghub", p["loghub_full_dir"] / f, lab, sc))
        elif p["loghub_2k"] and p["loghub_2k"].exists():
            src.append(("loghub", p["loghub_2k"], "", "unlabelled_sample"))
        else:
            log.warning("LogHub OpenStack not found - clone https://github.com/logpai/loghub.git into data/raw/")
        return src

    def explore(self, sources):
        """Stage 1: raw-level exploration before parsing."""
        files = []
        for ds, fp, lab, sc in sources:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
            nonblank = [l for l in lines if l.strip()]
            rx = LOGHUB_RE if ds == "loghub" else KALAKI_RE
            well = [l for l in nonblank if rx.match(l)]
            dup = sum(c - 1 for c in Counter(well).values() if c > 1)
            files.append({
                "dataset": ds, "file": fp.name, "label": lab or "unlabelled", "scenario": sc,
                "size_mb": round(fp.stat().st_size / 1e6, 2), "total_lines": len(lines),
                "blank_lines": len(lines) - len(nonblank), "log_records": len(well),
                "non_record_lines": len(nonblank) - len(well),
                "exact_duplicate_records": dup,
                "sample_records": [l[:250] for l in well[:3]],
                "sample_non_record_lines": [l[:160] for l in nonblank if not rx.match(l)][:3],
            })
            log.info(f"Explored {fp.name}: {len(lines):,} lines, {len(well):,} log records")
        return files

    def run(self):
        if not self.paths["templates"] or not self.paths["templates"].exists():
            raise FileNotFoundError("AIT templates not found - clone "
                                    "https://github.com/ait-aecid/anomaly-detection-log-datasets.git into data/raw/")
        sources = self._sources()
        if not sources:
            raise FileNotFoundError("No OpenStack log files found. See README 'Get the data'.")
        files = self.explore(sources)

        matcher = TemplateMatcher(self.paths["templates"])
        log.info(f"Loaded {matcher.n} AIT event templates")
        rows, stats = [], []
        for ds, fp, lab, sc in sources:
            r, s = parse_file(fp, ds, matcher, lab, sc, log)
            s["dataset"] = ds
            rows += r
            stats.append(s)
            log.info(f"Parsed {fp.name}: {s['parsed']:,} records, {s['template_matched']:,} matched a template")
        df = to_frame(rows)
        df.to_csv(OUT / "structured_logs.csv", index=False)

        fields_available = {}
        for ds, g in df.groupby("dataset"):
            fields_available[ds] = {c: bool(g[c].notna().any() and (g[c].astype(str) != "").any())
                                    for c in ["timestamp", "pid", "service", "level", "component", "request_id",
                                              "instance_id", "api_latency_s", "spawn_seconds"]}
        overview = {
            "files": files,
            "datasets": {ds: {
                "records": int(len(g)),
                "label_distribution_records": g["file_label"].replace("", "unlabelled").value_counts().to_dict(),
                "time_range": [str(g["timestamp"].min()), str(g["timestamp"].max())] if g["timestamp"].notna().any()
                else "not available in this dataset",
                "instances": int(g.loc[g["instance_id"] != "", "instance_id"].nunique()),
            } for ds, g in df.groupby("dataset")},
            "fields_available": fields_available,
            "not_available_anywhere": ["CPU usage time series", "memory usage time series",
                                       "host metrics (these are NOT in the OpenStack logs and are not invented)"],
            "label_granularity": "Labels are per source file / failure scenario. Sequences = all lines of one VM "
                                 "instance. An instance is anomalous if it comes from an abnormal-scenario file "
                                 "(same convention as AIT openstack_parse.py).",
        }
        with open(OUT / "dataset_overview.json", "w") as f:
            json.dump(overview, f, indent=2, default=str)

        tot = {k: sum(s[k] for s in stats) for k in ("lines", "blank", "malformed", "continuation", "parsed",
                                                       "template_matched")}
        summary = {
            "files": stats, "totals": tot,
            "template_match_rate": round(tot["template_matched"] / max(tot["parsed"], 1), 4),
            "unmatched_examples": df.loc[df["event_id"] == 0, "content"].str[:160].drop_duplicates().head(8).tolist(),
            "records_with_instance_id": int((df["instance_id"] != "").sum()),
            "field_documentation": FIELD_DOCS,
            "note": "continuation = multi-line tracebacks / XML dumps that belong to the previous record; "
                    "malformed = other lines without level + component. Both are counted and skipped.",
        }
        with open(OUT / "parsing_summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)
        log.info(f"structured_logs.csv: {len(df):,} rows | template match rate {summary['template_match_rate']:.1%}")
        return df, overview, summary
