"""
Data loading, cleaning, feature engineering, and leakage-safe splitting
for the MovieLens (ml-latest-small) dataset.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "ml-latest-small"


def load_raw_data(data_dir: str | Path = DEFAULT_DATA_DIR) -> Dict[str, pd.DataFrame]:
    """Load raw MovieLens CSV tables."""
    data_dir = Path(data_dir)
    movies = pd.read_csv(data_dir / "movies.csv")
    ratings = pd.read_csv(data_dir / "ratings.csv")
    tags = pd.read_csv(data_dir / "tags.csv")
    links = pd.read_csv(data_dir / "links.csv")
    return {
        "movies": movies,
        "ratings": ratings,
        "tags": tags,
        "links": links,
    }


def extract_release_year(title: str) -> float:
    """Extract 4-digit release year from MovieLens title like 'Toy Story (1995)'."""
    if not isinstance(title, str):
        return np.nan
    match = re.search(r"\((\d{4})\)\s*$", title.strip())
    if match:
        year = int(match.group(1))
        if 1880 <= year <= 2030:
            return float(year)
    return np.nan


def strip_year_from_title(title: str) -> str:
    """Remove trailing release year from movie title."""
    if not isinstance(title, str):
        return ""
    return re.sub(r"\s*\(\d{4}\)\s*$", "", title.strip())


def parse_genre_list(genre_text: str) -> List[str]:
    """Split MovieLens pipe-separated genres into a plain list."""
    if not isinstance(genre_text, str) or genre_text == "(no genres listed)":
        return []
    return genre_text.split("|")


def join_tags(tag_series: pd.Series) -> str:
    """Combine all tags for one movie into a single space-separated string."""
    return " ".join(tag_series.tolist())


def double_genres_text(genre_list: List[str]) -> str:
    """Repeat genre names twice so genres carry stronger TF-IDF weight than tags."""
    return " ".join(genre_list + genre_list)


def compute_high_rating_ratio(rating_series: pd.Series) -> float:
    """Fraction of ratings that are 4.0 stars or higher."""
    return float((rating_series >= 4.0).mean())


def clean_and_enrich_data(
    raw: Dict[str, pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """
    Clean movies, ratings, and tags tables and engineer domain features.
    Returns (movies_clean, ratings_clean, tags_clean, cleaning_report).
    """
    movies = raw["movies"].copy()
    ratings = raw["ratings"].copy()
    tags = raw["tags"].copy()

    report: Dict[str, int] = {
        "raw_movies": len(movies),
        "raw_ratings": len(ratings),
        "raw_tags": len(tags),
        "missing_ratings_dropped": 0,
        "duplicate_ratings_dropped": 0,
        "invalid_ratings_dropped": 0,
        "duplicate_movies_dropped": 0,
        "movies_without_genres": 0,
        "movies_missing_year": 0,
    }

    # 1. Clean movies
    before_m = len(movies)
    movies = movies.dropna(subset=["movieId", "title"]).drop_duplicates(subset=["movieId"])
    report["duplicate_movies_dropped"] = before_m - len(movies)
    movies["movieId"] = movies["movieId"].astype(int)
    movies["genres"] = movies["genres"].fillna("(no genres listed)")
    report["movies_without_genres"] = int((movies["genres"] == "(no genres listed)").sum())

    movies["release_year"] = movies["title"].apply(extract_release_year)
    report["movies_missing_year"] = int(movies["release_year"].isna().sum())
    median_year = float(movies["release_year"].median())
    movies["release_year_filled"] = movies["release_year"].fillna(median_year).astype(int)
    movies["decade"] = (movies["release_year_filled"] // 10 * 10).astype(int)
    movies["clean_title"] = movies["title"].apply(strip_year_from_title)
    movies["genre_list"] = movies["genres"].apply(parse_genre_list)
    movies["num_genres"] = movies["genre_list"].apply(len)

    # 2. Clean ratings
    before_r = len(ratings)
    ratings = ratings.dropna(subset=["userId", "movieId", "rating", "timestamp"])
    report["missing_ratings_dropped"] = before_r - len(ratings)

    ratings["userId"] = ratings["userId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings["rating"] = ratings["rating"].astype(float)

    # Validate rating range [0.5, 5.0]
    valid_mask = (ratings["rating"] >= 0.5) & (ratings["rating"] <= 5.0)
    report["invalid_ratings_dropped"] = int((~valid_mask).sum())
    ratings = ratings[valid_mask].copy()

    # Keep only ratings for valid movies
    ratings = ratings[ratings["movieId"].isin(movies["movieId"])].copy()

    # Deduplicate (userId, movieId) keeping most recent rating
    before_dedup = len(ratings)
    ratings = ratings.sort_values("timestamp").drop_duplicates(
        subset=["userId", "movieId"], keep="last"
    )
    report["duplicate_ratings_dropped"] = before_dedup - len(ratings)

    # Temporal features
    ratings["datetime"] = pd.to_datetime(ratings["timestamp"], unit="s")
    ratings["rating_year"] = ratings["datetime"].dt.year
    ratings["rating_month"] = ratings["datetime"].dt.month
    ratings["rating_dayofweek"] = ratings["datetime"].dt.dayofweek

    # 3. Clean tags & aggregate per movie
    tags = tags.dropna(subset=["movieId", "tag"]).copy()
    tags["movieId"] = tags["movieId"].astype(int)
    tags["tag_clean"] = tags["tag"].astype(str).str.lower().str.strip()
    tags = tags[tags["tag_clean"] != ""].drop_duplicates(subset=["userId", "movieId", "tag_clean"])

    movie_tags = (
        tags.groupby("movieId")["tag_clean"]
        .apply(join_tags)
        .reset_index()
        .rename(columns={"tag_clean": "tags_text"})
    )
    movies = movies.merge(movie_tags, on="movieId", how="left")
    movies["tags_text"] = movies["tags_text"].fillna("")

    # Build combined content soup for content-based model (genres repeated 2x for stronger signal)
    movies["content_soup"] = (
        movies["genre_list"].apply(double_genres_text)
        + " "
        + movies["tags_text"]
        + " decade_"
        + movies["decade"].astype(str)
    ).str.strip()

    report["clean_movies"] = len(movies)
    report["clean_ratings"] = len(ratings)
    report["clean_tags"] = len(tags)
    report["unique_users"] = int(ratings["userId"].nunique())
    report["rated_movies"] = int(ratings["movieId"].nunique())

    return movies.reset_index(drop=True), ratings.reset_index(drop=True), tags.reset_index(drop=True), report


def chronological_per_user_split(
    ratings: pd.DataFrame,
    test_ratio: float = 0.2,
    min_train_ratings: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Leakage-safe per-user chronological train/test split.
    For each user, sort interactions by timestamp and hold out the most recent `test_ratio`
    interactions as test, ensuring at least `min_train_ratings` remain in train.
    """
    train_parts = []
    test_parts = []

    for _, group in ratings.sort_values("timestamp").groupby("userId", sort=False):
        n = len(group)
        n_test = max(1, int(round(n * test_ratio)))
        if n - n_test < min_train_ratings:
            n_test = max(0, n - min_train_ratings)
        if n_test == 0:
            train_parts.append(group)
        else:
            train_parts.append(group.iloc[:-n_test])
            test_parts.append(group.iloc[-n_test:])

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else ratings.iloc[0:0].copy()
    return train_df, test_df


def compute_movie_stats(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    min_votes_quantile: float = 0.75,
) -> pd.DataFrame:
    """
    Compute per-movie rating statistics and IMDB Bayesian Weighted Rating (WR)
    using ONLY the provided ratings split (prevents leakage when passed train_df).
    """
    stats = (
        ratings.groupby("movieId")["rating"]
        .agg(rating_count="count", rating_mean="mean", rating_std="std")
        .reset_index()
    )
    stats["rating_std"] = stats["rating_std"].fillna(0.0)

    c_mean = float(ratings["rating"].mean())
    m_threshold = max(10.0, float(stats["rating_count"].quantile(min_votes_quantile)))

    v = stats["rating_count"]
    r = stats["rating_mean"]
    stats["weighted_rating"] = (v / (v + m_threshold)) * r + (m_threshold / (v + m_threshold)) * c_mean

    base_movies = movies.drop(
        columns=["rating_count", "rating_mean", "rating_std", "weighted_rating"],
        errors="ignore",
    )
    enriched = base_movies.merge(stats, on="movieId", how="left")
    enriched["rating_count"] = enriched["rating_count"].fillna(0).astype(int)
    enriched["rating_mean"] = enriched["rating_mean"].fillna(c_mean)
    enriched["rating_std"] = enriched["rating_std"].fillna(0.0)
    enriched["weighted_rating"] = enriched["weighted_rating"].fillna(c_mean)
    return enriched


def compute_user_stats(ratings: pd.DataFrame) -> pd.DataFrame:
    """Compute per-user activity and rating behavior features."""
    u_stats = (
        ratings.groupby("userId")
        .agg(
            rating_count=("rating", "count"),
            rating_mean=("rating", "mean"),
            rating_std=("rating", "std"),
            min_ts=("timestamp", "min"),
            max_ts=("timestamp", "max"),
            high_rating_ratio=("rating", compute_high_rating_ratio),
        )
        .reset_index()
    )
    u_stats["rating_std"] = u_stats["rating_std"].fillna(0.0)
    u_stats["active_span_days"] = (u_stats["max_ts"] - u_stats["min_ts"]) / 86400.0
    return u_stats


def get_all_genres(movies: pd.DataFrame) -> List[str]:
    """Return sorted list of all valid genres."""
    genres = set()
    for gl in movies["genre_list"]:
        genres.update(gl)
    return sorted(genres)


def build_genre_matrix(movies: pd.DataFrame, genres: List[str] | None = None) -> Tuple[pd.DataFrame, List[str]]:
    """Build a binary movie x genre DataFrame indexed by movieId."""
    if genres is None:
        genres = get_all_genres(movies)
    mat = np.zeros((len(movies), len(genres)), dtype=np.float32)
    genre_to_idx = {g: i for i, g in enumerate(genres)}
    for row_idx, gl in enumerate(movies["genre_list"]):
        for g in gl:
            if g in genre_to_idx:
                mat[row_idx, genre_to_idx[g]] = 1.0
    df = pd.DataFrame(mat, index=movies["movieId"].values, columns=genres)
    df.index.name = "movieId"
    return df, genres


def build_interaction_matrix(
    ratings: pd.DataFrame,
) -> Tuple[csr_matrix, Dict[int, int], Dict[int, int], Dict[int, int], Dict[int, int], float]:
    """
    Build a sparse user-item interaction matrix (CSR).
    Returns:
      matrix, user_to_idx, idx_to_user, movie_to_idx, idx_to_movie, sparsity
    """
    unique_users = sorted(ratings["userId"].unique().tolist())
    unique_movies = sorted(ratings["movieId"].unique().tolist())

    user_to_idx = {u: i for i, u in enumerate(unique_users)}
    idx_to_user = {i: u for u, i in user_to_idx.items()}
    movie_to_idx = {m: i for i, m in enumerate(unique_movies)}
    idx_to_movie = {i: m for m, i in movie_to_idx.items()}

    rows = ratings["userId"].map(user_to_idx).values
    cols = ratings["movieId"].map(movie_to_idx).values
    vals = ratings["rating"].values.astype(np.float32)

    mat = csr_matrix((vals, (rows, cols)), shape=(len(unique_users), len(unique_movies)), dtype=np.float32)
    total_cells = mat.shape[0] * mat.shape[1]
    sparsity = 1.0 - (mat.nnz / total_cells) if total_cells > 0 else 1.0

    return mat, user_to_idx, idx_to_user, movie_to_idx, idx_to_movie, sparsity
