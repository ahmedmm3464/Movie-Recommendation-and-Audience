"""
FastAPI Backend — Project 5: Movie Recommendation & Audience Mining (AIE323)

Run locally:
    uvicorn backend.main:app --reload

Endpoints:
    GET  /                       -> Serves the Netflix-style Frontend (frontend/index.html)
    GET  /docs                   -> Interactive Swagger API documentation
    GET  /api/health             -> Dataset summary & available genres/models
    GET  /api/movies/search      -> Search movies by title (returns movieId, title, genres, year)
    POST /api/recommend          -> Live recommendations + Trending + Because You Watched + Audience Persona
    GET  /api/similar/{movie_id} -> Content-similar movies for any movieId
    GET  /api/users/{user_id}    -> Existing MovieLens user history & stats
    POST /api/upload-csv         -> Parse uploaded CSV (title,rating or movieId,rating)
    GET  /api/clusters           -> Audience Mining personas, 2D PCA points & genre heatmap
    GET  /api/evaluation         -> Model comparison, Cold-Start RMSE, and EDA distributions
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import joblib
import pandas as pd
from pydantic import BaseModel, Field

from src.clustering import predict_user_cluster
from src.models import (
    get_similar_movies,
    get_user_ratings_dict,
    recommend_content,
    recommend_hybrid,
    recommend_item_cf,
    recommend_popularity,
    recommend_svd,
    recommend_user_cf,
)
from src.posters import fetch_posters_batch, load_imdb_lookup

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_PATH = PROJECT_ROOT / "models" / "artifacts.joblib"
DATA_DIR = PROJECT_ROOT / "data" / "ml-latest-small"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

app = FastAPI(
    title="NETMINE — Movie Recommendation & Audience Mining API",
    description="FastAPI REST backend serving real trained collaborative filtering, SVD, content-based, hybrid, and K-Means clustering models.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- LOAD REAL TRAINED ARTIFACTS ONCE AT STARTUP ----
if not ARTIFACTS_PATH.exists():
    raise RuntimeError(
        f"Trained artifacts not found at {ARTIFACTS_PATH}. Run `python -m src.train_pipeline` first."
    )

ARTIFACTS = joblib.load(ARTIFACTS_PATH)
MOVIES_DF: pd.DataFrame = ARTIFACTS["movies"]
RATINGS_DF: pd.DataFrame = ARTIFACTS["ratings"]
MODELS: dict = ARTIFACTS["models"]
CLUSTER_MODEL: dict = ARTIFACTS["cluster_model"]
COMPARISON_DF: pd.DataFrame = ARTIFACTS["comparison_df"]
COLD_START_DF: pd.DataFrame = ARTIFACTS["cold_start_df"]
CLEANING_REPORT: dict = ARTIFACTS["cleaning_report"]

IMDB_MAP: Dict[int, str] = load_imdb_lookup(DATA_DIR)
POSTER_CACHE: Dict[int, Optional[str]] = {}

POPULAR_MOVIES = MOVIES_DF.sort_values("rating_count", ascending=False).reset_index(drop=True)
TITLE_TO_ID: Dict[str, int] = dict(zip(POPULAR_MOVIES["title"], POPULAR_MOVIES["movieId"].astype(int)))
ID_TO_TITLE: Dict[int, str] = dict(zip(POPULAR_MOVIES["movieId"].astype(int), POPULAR_MOVIES["title"]))
ID_TO_YEAR: Dict[int, int] = dict(
    zip(POPULAR_MOVIES["movieId"].astype(int), POPULAR_MOVIES["release_year_filled"].astype(int))
)
LOWER_TITLE_TO_ID: Dict[str, int] = {t.lower(): mid for t, mid in TITLE_TO_ID.items()}

AVAILABLE_MODELS = [
    "Hybrid (Item-CF + SVD + Content)",
    "Item-Based CF",
    "User-Based CF",
    "SVD Matrix Factorization",
    "Genre Content-Based",
    "Popularity Baseline",
]


# ---- REQUEST SCHEMAS ----
class RecommendRequest(BaseModel):
    model: str = Field(default="Hybrid (Item-CF + SVD + Content)")
    ratings: Dict[str, float] = Field(default_factory=dict)
    user_id: Optional[int] = Field(default=None)
    top_n: int = Field(default=10, ge=1, le=25)
    genres: List[str] = Field(default_factory=list)
    min_year: int = Field(default=1930, ge=1880, le=2030)
    max_year: int = Field(default=2018, ge=1880, le=2030)
    fetch_posters: bool = Field(default=True)


# ---- SIMPLE HELPER FUNCTIONS ----
def score_to_match_pct(score: float, is_similarity: bool = False) -> int:
    if is_similarity:
        return int(min(99, max(65, round(60 + score * 39))))
    return int(min(99, max(60, round(50 + (score / 5.0) * 49))))


def get_posters_for_df(df: pd.DataFrame, fetch_enabled: bool) -> Dict[int, Optional[str]]:
    if not fetch_enabled or df.empty:
        return {}
    missing = []
    for r in df.itertuples(index=False):
        mid = int(r.movieId)
        if mid not in POSTER_CACHE:
            missing.append((mid, str(r.title), IMDB_MAP.get(mid)))
    if missing:
        fetched = fetch_posters_batch(missing)
        POSTER_CACHE.update(fetched)
    return {int(r.movieId): POSTER_CACHE.get(int(r.movieId)) for r in df.itertuples(index=False)}


def df_to_movie_cards(
    df: pd.DataFrame,
    fetch_posters: bool = True,
    is_similarity: bool = False,
) -> List[dict]:
    if df is None or df.empty:
        return []
    posters = get_posters_for_df(df, fetch_posters)
    cards = []
    for rank, r in enumerate(df.itertuples(index=False), start=1):
        mid = int(r.movieId)
        score = float(r.score)
        genre_list = [g for g in str(r.genres).split("|") if g and g != "(no genres listed)"]
        cards.append({
            "rank": rank,
            "movieId": mid,
            "title": str(r.title),
            "year": ID_TO_YEAR.get(mid, 2000),
            "genres": genre_list,
            "score": round(score, 2),
            "match_pct": score_to_match_pct(score, is_similarity=is_similarity),
            "explanation": str(r.explanation),
            "poster_url": posters.get(mid),
        })
    return cards


def filter_recommendations(
    recs: pd.DataFrame,
    genres: List[str],
    min_year: int,
    max_year: int,
    top_n: int,
) -> pd.DataFrame:
    if recs is None or recs.empty:
        return pd.DataFrame()
    recs = recs.copy()
    recs["year"] = recs["movieId"].map(ID_TO_YEAR).fillna(2000).astype(int)
    recs = recs[(recs["year"] >= min_year) & (recs["year"] <= max_year)]
    if genres:
        keep = []
        for gstr in recs["genres"]:
            movie_genres = str(gstr).split("|")
            keep.append(any(g in movie_genres for g in genres))
        recs = recs[keep]
    return recs.head(top_n).reset_index(drop=True)


def run_model_by_name(
    model_name: str,
    user_ratings: Dict[int, float],
    n: int,
    user_id: Optional[int] = None,
) -> pd.DataFrame:
    if model_name == "Hybrid (Item-CF + SVD + Content)":
        return recommend_hybrid(MODELS, user_ratings, n=n, user_id=user_id)
    if model_name == "Item-Based CF":
        return recommend_item_cf(MODELS["item_cf"], user_ratings, n=n)
    if model_name == "User-Based CF":
        return recommend_user_cf(MODELS["user_cf"], user_ratings, n=n, user_id=user_id)
    if model_name == "SVD Matrix Factorization":
        return recommend_svd(MODELS["svd"], user_ratings, n=n, user_id=user_id)
    if model_name == "Genre Content-Based":
        return recommend_content(MODELS["content"], user_ratings, n=n)
    return recommend_popularity(MODELS["popularity"], user_ratings, n=n)


def find_top_rated_movie_id(user_ratings: Dict[int, float]) -> int:
    best_mid = -1
    best_val = -1.0
    for mid, val in user_ratings.items():
        if val > best_val:
            best_val = val
            best_mid = mid
    return best_mid


# ---- API ENDPOINTS ----

@app.get("/api/health")
def api_health() -> dict:
    return {
        "status": "ok",
        "cleaning_report": CLEANING_REPORT,
        "models": AVAILABLE_MODELS,
        "genres": sorted(CLUSTER_MODEL["genres"]),
        "user_count": int(RATINGS_DF["userId"].nunique()),
        "user_id_min": int(RATINGS_DF["userId"].min()),
        "user_id_max": int(RATINGS_DF["userId"].max()),
    }


@app.get("/api/movies/search")
def api_search_movies(
    q: str = Query(default="", description="Search query"),
    limit: int = Query(default=25, ge=1, le=100),
) -> dict:
    query = q.strip().lower()
    if not query:
        subset = POPULAR_MOVIES.head(limit)
    else:
        mask = POPULAR_MOVIES["title"].str.lower().str.contains(query, regex=False)
        subset = POPULAR_MOVIES[mask].head(limit)

    items = []
    for r in subset.itertuples(index=False):
        items.append({
            "movieId": int(r.movieId),
            "title": str(r.title),
            "genres": str(r.genres),
            "year": int(r.release_year_filled),
            "rating_count": int(r.rating_count),
        })
    return {"movies": items}


@app.get("/api/users/{user_id}")
def api_get_user(user_id: int) -> dict:
    sub = RATINGS_DF[RATINGS_DF["userId"] == user_id]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found.")

    merged = (
        sub.merge(MOVIES_DF[["movieId", "title", "genres"]], on="movieId", how="left")
        .sort_values(["rating", "timestamp"], ascending=[False, False])
    )
    ratings_dict = get_user_ratings_dict(RATINGS_DF, user_id)
    top_history = [
        {"movieId": int(r.movieId), "title": str(r.title), "genres": str(r.genres), "rating": float(r.rating)}
        for r in merged.head(10).itertuples(index=False)
    ]
    return {
        "user_id": user_id,
        "rating_count": int(len(sub)),
        "rating_mean": round(float(sub["rating"].mean()), 2),
        "ratings": {str(k): v for k, v in ratings_dict.items()},
        "top_history": top_history,
    }


@app.post("/api/recommend")
def api_recommend(req: RecommendRequest) -> dict:
    # Convert string keys from JSON into validated {movieId: rating}
    user_ratings: Dict[int, float] = {}
    for key, val in req.ratings.items():
        try:
            mid = int(key)
            r = float(val)
            if mid in ID_TO_TITLE and 0.5 <= r <= 5.0:
                user_ratings[mid] = r
        except ValueError:
            continue

    if req.user_id is not None and not user_ratings:
        user_ratings = get_user_ratings_dict(RATINGS_DF, req.user_id)

    pool_n = max(req.top_n * 5, 50)
    raw_recs = run_model_by_name(req.model, user_ratings, n=pool_n, user_id=req.user_id)
    recs_df = filter_recommendations(raw_recs, req.genres, req.min_year, req.max_year, req.top_n)

    rec_cards = df_to_movie_cards(recs_df, fetch_posters=req.fetch_posters, is_similarity=False)
    hero_card = rec_cards[0] if rec_cards else None

    # Trending row (Popularity Baseline)
    trend_df = recommend_popularity(MODELS["popularity"], user_ratings, n=5)
    trending_cards = df_to_movie_cards(trend_df, fetch_posters=req.fetch_posters, is_similarity=False)

    # Because You Watched row
    because_title = None
    because_cards: List[dict] = []
    if user_ratings:
        fav_mid = find_top_rated_movie_id(user_ratings)
        if fav_mid in ID_TO_TITLE:
            because_title = ID_TO_TITLE[fav_mid]
            sim_df = get_similar_movies(MODELS["content"], fav_mid, n=5)
            because_cards = df_to_movie_cards(sim_df, fetch_posters=req.fetch_posters, is_similarity=True)

    persona = predict_user_cluster(CLUSTER_MODEL, user_ratings, MOVIES_DF)

    return {
        "model": req.model,
        "hero": hero_card,
        "recommendations": rec_cards,
        "trending": trending_cards,
        "because_title": because_title,
        "because_you_watched": because_cards,
        "persona": persona,
    }


@app.get("/api/similar/{movie_id}")
def api_similar_movies(
    movie_id: int,
    n: int = Query(default=5, ge=1, le=20),
    fetch_posters: bool = Query(default=True),
) -> dict:
    if movie_id not in ID_TO_TITLE:
        raise HTTPException(status_code=404, detail=f"Movie {movie_id} not found.")
    sim_df = get_similar_movies(MODELS["content"], movie_id, n=n)
    return {
        "seed_movie_id": movie_id,
        "seed_title": ID_TO_TITLE[movie_id],
        "similar": df_to_movie_cards(sim_df, fetch_posters=fetch_posters, is_similarity=True),
    }


@app.post("/api/upload-csv")
async def api_upload_csv(file: UploadFile = File(...)) -> dict:
    raw_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")

    if "rating" not in df.columns:
        raise HTTPException(status_code=400, detail="CSV must include a 'rating' column.")

    parsed: Dict[str, float] = {}
    parsed_items: List[dict] = []
    skipped = 0

    if "movieId" in df.columns:
        for r in df.itertuples(index=False):
            try:
                mid = int(r.movieId)
                val = float(r.rating)
                if mid in ID_TO_TITLE and 0.5 <= val <= 5.0:
                    parsed[str(mid)] = val
                    parsed_items.append({"movieId": mid, "title": ID_TO_TITLE[mid], "rating": val})
                else:
                    skipped += 1
            except Exception:
                skipped += 1
    elif "title" in df.columns:
        for r in df.itertuples(index=False):
            try:
                t_key = str(r.title).strip().lower()
                val = float(r.rating)
                if t_key in LOWER_TITLE_TO_ID and 0.5 <= val <= 5.0:
                    mid = LOWER_TITLE_TO_ID[t_key]
                    parsed[str(mid)] = val
                    parsed_items.append({"movieId": mid, "title": ID_TO_TITLE[mid], "rating": val})
                else:
                    skipped += 1
            except Exception:
                skipped += 1
    else:
        raise HTTPException(status_code=400, detail="CSV must include either a 'movieId' or 'title' column.")

    return {
        "loaded_count": len(parsed),
        "skipped_count": skipped,
        "ratings": parsed,
        "items": parsed_items,
    }


@app.get("/api/clusters")
def api_clusters() -> dict:
    users_df = CLUSTER_MODEL["clustered_users"]
    genres = CLUSTER_MODEL["genres"]
    c_means = CLUSTER_MODEL["cluster_means"][genres]
    top_genres = c_means.mean().sort_values(ascending=False).head(12).index.tolist()

    heatmap_z = c_means[top_genres].round(3).values.tolist()
    heatmap_y = [CLUSTER_MODEL["personas"][int(c)]["name"] for c in c_means.index]

    return {
        "n_clusters": CLUSTER_MODEL["n_clusters"],
        "silhouette": CLUSTER_MODEL["silhouette"],
        "summary": CLUSTER_MODEL["summary_df"].to_dict(orient="records"),
        "eval": CLUSTER_MODEL["eval_df"].to_dict(orient="records"),
        "scatter": {
            "userId": users_df["userId"].astype(int).tolist(),
            "pc1": users_df["pc1"].round(3).tolist(),
            "pc2": users_df["pc2"].round(3).tolist(),
            "persona": users_df["persona"].tolist(),
            "rating_count": users_df["rating_count"].astype(int).tolist(),
            "rating_mean": users_df["rating_mean"].round(2).tolist(),
        },
        "heatmap": {
            "x": top_genres,
            "y": heatmap_y,
            "z": heatmap_z,
        },
    }


@app.get("/api/evaluation")
def api_evaluation() -> dict:
    r_dist = RATINGS_DF["rating"].value_counts().sort_index()
    g_exploded = MOVIES_DF["genre_list"].explode().value_counts().head(12)

    return {
        "comparison": COMPARISON_DF.to_dict(orient="records"),
        "cold_start": COLD_START_DF.to_dict(orient="records"),
        "eda": {
            "mean_rating": round(float(RATINGS_DF["rating"].mean()), 2),
            "median_user_ratings": int(RATINGS_DF.groupby("userId").size().median()),
            "median_movie_ratings": int(RATINGS_DF.groupby("movieId").size().median()),
            "sparsity_pct": CLEANING_REPORT["sparsity_pct"],
            "rating_distribution": {
                "ratings": [str(x) for x in r_dist.index.tolist()],
                "counts": [int(x) for x in r_dist.values.tolist()],
            },
            "top_genres": {
                "genres": g_exploded.index.tolist(),
                "counts": [int(x) for x in g_exploded.values.tolist()],
            },
        },
    }


# ---- SERVE SEPARATED FRONTEND FILES ----
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_frontend() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_file))
