"""Optional poster lookup through the TMDB API (key from the environment, never from git)."""
from __future__ import annotations

import os
from functools import lru_cache

import requests

from .logger import get_logger

log = get_logger(__name__)


def api_key(cfg: dict) -> str | None:
    return os.environ.get(cfg.get("api_key_env", "TMDB_API_KEY")) or None


@lru_cache(maxsize=2048)
def fetch_poster_url(movie_id: int, base_url: str, image_base: str, key: str, timeout: int = 5) -> str | None:
    """Return the poster URL or None (no key, offline, or no poster for this movie)."""
    try:
        r = requests.get(base_url.format(movie_id=movie_id), params={"api_key": key}, timeout=timeout)
        r.raise_for_status()
        path = r.json().get("poster_path")
        return f"{image_base}{path}" if path else None
    except (requests.RequestException, ValueError) as exc:
        log.warning("Poster lookup failed for %s: %s", movie_id, exc)
        return None


def poster_for(movie_id: int, poster_cfg: dict) -> str | None:
    key = api_key(poster_cfg)
    if not key:
        return None
    return fetch_poster_url(int(movie_id), poster_cfg["base_url"], poster_cfg["image_base"], key,
                            poster_cfg.get("timeout_seconds", 5))
