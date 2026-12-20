"""Training pipeline: ingest -> validate/clean -> vectorise -> persist."""
from __future__ import annotations

import json
import time

from .config import Paths, load_config
from .ingestion import ensure_raw_data
from .logger import get_logger
from .model import Recommender
from .preprocessing import load_and_build

log = get_logger(__name__)


def run_training(config_path: str | None = None, download: bool = False) -> Recommender:
    cfg = load_config(config_path)
    paths = Paths.from_config(cfg)
    t0 = time.perf_counter()
    ensure_raw_data(paths, cfg["ingestion"]["dataset_download_url"], force_download=download)
    catalog, report = load_and_build(paths, cfg["features"]["top_cast"], cfg["features"]["stem"])
    rec = Recommender.fit(catalog, cfg["features"], cfg["model"])
    rec.save(paths.artifacts_dir)
    paths.reports_dir.mkdir(exist_ok=True)
    report["train_seconds"] = round(time.perf_counter() - t0, 2)
    report["vocab_size"] = int(len(rec.features))
    (paths.reports_dir / "training_report.json").write_text(json.dumps(report, indent=2))
    log.info("Training finished in %.1fs", report["train_seconds"])
    return rec


def load_model(config_path: str | None = None) -> tuple[Recommender, dict]:
    cfg = load_config(config_path)
    paths = Paths.from_config(cfg)
    return Recommender.load(paths.artifacts_dir), cfg
