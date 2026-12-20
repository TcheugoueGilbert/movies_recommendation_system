"""Stage 0 - data ingestion: locate or download the TMDB CSV files."""
from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

from .config import Paths
from .exceptions import DataValidationError
from .logger import get_logger

log = get_logger(__name__)


def download_dataset(url: str, dest_dir: Path) -> None:
    """Download and extract the TMDB zip (optional; the repo ships the CSVs)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / Path(url).name
    log.info("Downloading %s", url)
    urllib.request.urlretrieve(url, zip_path)  # noqa: S310 - trusted, configured URL
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)
    log.info("Extracted dataset into %s", dest_dir)


def ensure_raw_data(paths: Paths, download_url: str | None = None, force_download: bool = False) -> None:
    missing = [p for p in (paths.movies_csv, paths.credits_csv) if not p.exists()]
    if force_download or (missing and download_url):
        download_dataset(download_url, paths.raw_dir)
        missing = [p for p in (paths.movies_csv, paths.credits_csv) if not p.exists()]
    if missing:
        raise DataValidationError(
            "Missing raw data file(s): " + ", ".join(str(m) for m in missing)
            + ". Place the TMDB CSVs in the data/ folder or run `movierec ingest --download`."
        )
    log.info("Raw data found in %s", paths.raw_dir)
