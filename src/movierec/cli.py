"""Command line interface:  movierec {ingest,train,recommend,evaluate,report}"""
from __future__ import annotations

import argparse
import json
import sys

from .exceptions import MovieRecError


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="movierec", description="Content-based movie recommender")
    p.add_argument("--config", default=None, help="path to config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", help="check (or download) the raw TMDB files")
    s.add_argument("--download", action="store_true")
    s = sub.add_parser("train", help="run the full training pipeline")
    s.add_argument("--download", action="store_true")
    s = sub.add_parser("recommend", help="recommend movies similar to one or more titles")
    s.add_argument("titles", nargs="+")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--quality-weight", type=float, default=None)
    sub.add_parser("evaluate", help="offline evaluation of model variants -> reports/metrics.json")
    sub.add_parser("report", help="generate figures for the reports -> reports/figures")
    a = p.parse_args(argv)

    try:
        if a.cmd == "ingest":
            from .config import Paths, load_config
            from .ingestion import ensure_raw_data
            cfg = load_config(a.config)
            ensure_raw_data(Paths.from_config(cfg), cfg["ingestion"]["dataset_download_url"], a.download)
        elif a.cmd == "train":
            from .pipeline import run_training
            run_training(a.config, a.download)
        elif a.cmd == "recommend":
            from .pipeline import load_model
            rec, _ = load_model(a.config)
            for r in rec.recommend(a.titles, k=a.k, quality_weight=a.quality_weight):
                print(f"{r.score:5.3f}  {r.title} ({r.year})  [{', '.join(r.genres[:3])}]  why: {', '.join(r.why)}")
        elif a.cmd == "evaluate":
            from .reporting import run_evaluation
            print(json.dumps(run_evaluation(a.config), indent=2))
        elif a.cmd == "report":
            from .reporting import make_figures
            make_figures(a.config)
    except MovieRecError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
