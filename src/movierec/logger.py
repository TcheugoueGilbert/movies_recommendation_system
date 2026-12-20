"""Project logger: console + rotating timestamped file in ./logs."""
from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

_CONFIGURED = False


def get_logger(name: str = "movierec") -> logging.Logger:
    global _CONFIGURED
    logger = logging.getLogger(name)
    if not _CONFIGURED:
        fmt = logging.Formatter("[%(asctime)s] %(name)s - %(levelname)s - %(message)s")
        root = logging.getLogger("movierec")
        root.setLevel(logging.INFO)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        root.addHandler(sh)
        try:
            log_dir = Path("logs")
            log_dir.mkdir(exist_ok=True)
            fh = logging.FileHandler(log_dir / f"log_{datetime.now():%Y-%m-%d-%H-%M-%S}.log")
            fh.setFormatter(fmt)
            root.addHandler(fh)
        except OSError:  # read-only file systems (containers)
            pass
        _CONFIGURED = True
    return logger
