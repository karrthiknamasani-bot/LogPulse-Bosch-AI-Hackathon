"""
LogPulse - Milestone 1 pipeline.

  python main.py                 # all stages
  python main.py --stage ingest  # Stage 1+2 only
  python main.py --stage metrics # Stage 3 only (needs ingest)
  python main.py --stage detect  # Stage 4 only (needs metrics)
  python main.py --stage report  # write reports/milestone1_report.md
"""
import argparse
import sys
import time

from utils.config import get_logger

log = get_logger("LogPulse")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "ingest", "metrics", "detect", "report"])
    ap.add_argument("--train-frac", type=float, default=0.2, help="share of NORMAL sequences used for training")
    a = ap.parse_args()
    t0 = time.time()
    try:
        df = None
        if a.stage in ("all", "ingest"):
            from agents.ingestion_agent import IngestionAgent
            log.info("=== Stage 1-2: ingest, explore, parse ===")
            df, _, _ = IngestionAgent().run()
        if a.stage in ("all", "metrics"):
            from agents.analysis_agent import AnalysisAgent
            log.info("=== Stage 3: key events and metrics ===")
            AnalysisAgent().run(df)
        if a.stage in ("all", "detect"):
            from agents.anomaly_agent import AnomalyAgent
            log.info("=== Stage 4: anomaly detection + evaluation ===")
            AnomalyAgent(a.train_frac).run()
        if a.stage in ("all", "report"):
            from utils.report import write_report
            log.info("=== Stage 5: report ===")
            write_report()
    except FileNotFoundError as e:
        log.error(str(e))
        sys.exit(1)
    log.info(f"Done in {time.time() - t0:.1f}s. Start the dashboard with:  streamlit run app.py")


if __name__ == "__main__":
    main()
