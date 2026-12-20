"""Configuration loading (YAML) with project-root resolution."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@dataclass(frozen=True)
class Paths:
    raw_dir: Path
    movies_csv: Path
    credits_csv: Path
    artifacts_dir: Path
    reports_dir: Path

    @classmethod
    def from_config(cls, cfg: dict[str, Any], root: Path = PROJECT_ROOT) -> "Paths":
        p = cfg["paths"]
        raw = root / p["raw_dir"]
        return cls(
            raw_dir=raw,
            movies_csv=raw / p["movies_csv"],
            credits_csv=raw / p["credits_csv"],
            artifacts_dir=root / p["artifacts_dir"],
            reports_dir=root / p["reports_dir"],
        )
