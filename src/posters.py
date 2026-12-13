"""
Simple, fast movie poster fetcher using IMDb's public suggestion endpoint
with exact imdbId lookup (from MovieLens links.csv) + title fallback.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
import urllib.parse
import urllib.request

import pandas as pd


def load_imdb_lookup(data_dir: Path) -> Dict[int, str]:
    """Load {movieId: 'tt0114709'} mapping from MovieLens links.csv."""
    links_path = data_dir / "links.csv"
    if not links_path.exists():
        return {}
    df = pd.read_csv(links_path).dropna(subset=["movieId", "imdbId"])
    return {
        int(r.movieId): f"tt{int(r.imdbId):07d}"
        for r in df[["movieId", "imdbId"]].itertuples(index=False)
    }


def _clean_title_for_search(title: str) -> str:
    """Convert 'Matrix, The (1999)' -> 'The Matrix' for cleaner fallback search."""
    t = re.sub(r"\s*\(\d{4}\)\s*$", "", str(title)).strip()
    m = re.match(r"^(.*),\s*(The|A|An)$", t, flags=re.IGNORECASE)
    if m:
        t = f"{m.group(2)} {m.group(1)}"
    return t


def _query_imdb_suggestion(query: str, timeout: float = 2.5) -> Optional[str]:
    """Fetch poster URL from IMDb public suggestion JSON (returns None if offline/missing)."""
    q = urllib.parse.quote(query.strip().lower())
    url = f"https://v3.sg.media-imdb.com/suggestion/x/{q}.json"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for item in data.get("d", []):
            img = item.get("i", {}).get("imageUrl")
            if img:
                # Request crisp 360px-wide poster for fast loading
                return img.replace("._V1_.jpg", "._V1_UX360_.jpg")
    except Exception:
        return None
    return None


def fetch_poster_url(title: str, imdb_id: Optional[str] = None) -> Optional[str]:
    """Fetch a single movie poster URL (tries exact imdbId first, then cleaned title)."""
    if imdb_id:
        url = _query_imdb_suggestion(imdb_id)
        if url:
            return url
    return _query_imdb_suggestion(_clean_title_for_search(title))


def fetch_posters_batch(
    movies_list: List[Tuple[int, str, Optional[str]]],
    max_workers: int = 8,
) -> Dict[int, Optional[str]]:
    """Fetch poster URLs for a list of (movieId, title, imdb_id) in parallel."""
    results: Dict[int, Optional[str]] = {}
    if not movies_list:
        return results

    def _task(item: Tuple[int, str, Optional[str]]) -> Tuple[int, Optional[str]]:
        mid, title, imdb_id = item
        return mid, fetch_poster_url(title, imdb_id)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for mid, url in pool.map(_task, movies_list):
            results[mid] = url
    return results
