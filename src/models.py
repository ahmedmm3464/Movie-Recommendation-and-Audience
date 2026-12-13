"""
Simple, easy-to-understand recommendation functions (no complex classes).

Each algorithm has simple functions:
  - fit_<model>(train_ratings, movies, ...) -> dict of trained data
  - predict_<model>(model, user_id, movie_id) -> float rating in [0.5, 5.0]
  - recommend_<model>(model, user_ratings_dict, n=10) -> DataFrame of Top-N movies

Models included:
  1. Popularity Baseline (Bayesian Weighted Rating)
  2. Genre Content-Based Baseline (TF-IDF + Cosine Similarity on genres & tags)
  3. User-Based Collaborative Filtering (Mean-Centered Cosine k-NN)
  4. Item-Based Collaborative Filtering (Adjusted Cosine k-NN)
  5. Matrix Factorization (TruncatedSVD)
  6. Hybrid Recommender (combines Item-CF + SVD + Content-Based)
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data_prep import build_interaction_matrix, compute_movie_stats


def clip_rating(value: float) -> float:
    """Keep predicted ratings inside the valid MovieLens range [0.5, 5.0]."""
    return float(np.clip(value, 0.5, 5.0))


def get_user_ratings_dict(ratings_df: pd.DataFrame, user_id: int) -> Dict[int, float]:
    """Helper: return {movieId: rating} for one user."""
    sub = ratings_df[ratings_df["userId"] == user_id]
    return dict(zip(sub["movieId"].astype(int), sub["rating"].astype(float)))


# 1. POPULARITY BASELINE (IMDB Bayesian Weighted Rating)

def fit_popularity_model(train_ratings: pd.DataFrame, movies: pd.DataFrame) -> dict:
    """Rank movies by Bayesian weighted rating (used as baseline & cold-start fallback)."""
    global_mean = float(train_ratings["rating"].mean())
    ranked = compute_movie_stats(movies, train_ratings).sort_values(
        ["weighted_rating", "rating_count"], ascending=[False, False]
    ).reset_index(drop=True)

    return {
        "name": "Popularity Baseline",
        "global_mean": global_mean,
        "ranked_movies": ranked,
        "movie_scores": dict(zip(ranked["movieId"], ranked["weighted_rating"])),
    }


def predict_popularity(model: dict, user_id: int, movie_id: int) -> float:
    return clip_rating(model["movie_scores"].get(movie_id, model["global_mean"]))


def _format_popularity_reason(row: pd.Series) -> str:
    return f"Popular crowd favorite ({row['rating_mean']:.2f}★ from {int(row['rating_count'])} ratings)"


def _sort_by_value_desc(item: tuple) -> float:
    return float(item[1])


def recommend_popularity(model: dict, user_ratings: Dict[int, float], n: int = 10) -> pd.DataFrame:
    seen = set(user_ratings.keys())
    recs = model["ranked_movies"][~model["ranked_movies"]["movieId"].isin(seen)].head(n).copy()
    recs["score"] = recs["weighted_rating"].round(3)
    recs["explanation"] = recs.apply(_format_popularity_reason, axis=1)
    return recs[["movieId", "title", "genres", "score", "explanation"]].reset_index(drop=True)


# 2. GENRE CONTENT-BASED BASELINE (TF-IDF + Cosine Similarity)

def fit_content_model(train_ratings: pd.DataFrame, movies: pd.DataFrame) -> dict:
    """Build TF-IDF feature vectors from movie genres, tags, and release decade."""
    movies_df = movies.reset_index(drop=True).copy()
    movie_to_idx = {int(mid): i for i, mid in enumerate(movies_df["movieId"].values)}

    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b[\w\-]+\b",
        max_features=1500,
        stop_words="english",
    )
    tfidf_matrix = vectorizer.fit_transform(movies_df["content_soup"].fillna(""))

    # Store each training user's ratings for fast rating prediction
    user_ratings_map = {}
    for uid, grp in train_ratings.groupby("userId"):
        user_ratings_map[int(uid)] = dict(zip(grp["movieId"].astype(int), grp["rating"].astype(float)))

    return {
        "name": "Genre Content-Based",
        "global_mean": float(train_ratings["rating"].mean()),
        "movies_df": movies_df,
        "movie_to_idx": movie_to_idx,
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "user_ratings_map": user_ratings_map,
    }


def get_similar_movies(content_model: dict, movie_id: int, n: int = 10) -> pd.DataFrame:
    """Find top-N movies with the most similar genres and tags to a chosen movie."""
    m2i = content_model["movie_to_idx"]
    if movie_id not in m2i:
        return pd.DataFrame(columns=["movieId", "title", "genres", "score", "explanation"])

    idx = m2i[movie_id]
    tfidf = content_model["tfidf_matrix"]
    movies_df = content_model["movies_df"]

    sims = cosine_similarity(tfidf[idx], tfidf).ravel()
    sims[idx] = -1.0  # exclude the movie itself
    top_idx = np.argsort(sims)[::-1][:n]

    seed_title = movies_df.iloc[idx]["title"]
    seed_genres = set(movies_df.iloc[idx]["genre_list"])

    rows = []
    for i in top_idx:
        row = movies_df.iloc[i]
        shared = sorted(seed_genres.intersection(row["genre_list"]))
        reason = ", ".join(shared[:3]) if shared else "similar tags/era"
        rows.append({
            "movieId": int(row["movieId"]),
            "title": row["title"],
            "genres": row["genres"],
            "score": round(float(sims[i]), 3),
            "explanation": f"Similar to '{seed_title}' ({reason})",
        })
    return pd.DataFrame(rows)


def predict_content(model: dict, user_id: int, movie_id: int, top_k: int = 20) -> float:
    """Predict a rating using the user's weighted average ratings on content-similar movies."""
    rmap = model["user_ratings_map"].get(user_id)
    m2i = model["movie_to_idx"]
    if not rmap or movie_id not in m2i:
        return model["global_mean"]

    user_mean = float(np.mean(list(rmap.values())))
    rated_mids = [m for m in rmap if m in m2i]
    if not rated_mids:
        return user_mean

    target_idx = m2i[movie_id]
    rated_idxs = [m2i[m] for m in rated_mids]
    rated_vals = np.array([rmap[m] for m in rated_mids], dtype=np.float32)

    sims = cosine_similarity(model["tfidf_matrix"][target_idx], model["tfidf_matrix"][rated_idxs]).ravel()
    if len(sims) > top_k:
        keep = np.argsort(sims)[-top_k:]
        sims, rated_vals = sims[keep], rated_vals[keep]

    pos = sims > 0.05
    if not np.any(pos):
        return user_mean
    return clip_rating(float(np.dot(sims[pos], rated_vals[pos]) / (np.sum(sims[pos]) + 1e-8)))


def recommend_content(model: dict, user_ratings: Dict[int, float], n: int = 10) -> pd.DataFrame:
    """Build a taste profile vector from the user's rated movies and find closest unseen movies."""
    m2i = model["movie_to_idx"]
    valid = {m: r for m, r in user_ratings.items() if m in m2i}
    if not valid:
        return pd.DataFrame(columns=["movieId", "title", "genres", "score", "explanation"])

    tfidf = model["tfidf_matrix"]
    movies_df = model["movies_df"]
    user_mean = float(np.mean(list(valid.values())))
    all_same = len(set(valid.values())) == 1

    # Weight higher-rated movies more strongly in the user's taste profile
    idxs, weights = [], []
    for m, r in valid.items():
        w = r if all_same else max(r - (user_mean - 0.5), 0.1)
        idxs.append(m2i[m])
        weights.append(w)

    profile = np.asarray(np.array(weights, dtype=np.float32) @ tfidf[idxs]).ravel()
    norm = np.linalg.norm(profile)
    if norm > 0:
        profile = profile / norm

    scores = np.asarray(tfidf.dot(profile)).ravel()
    for m in valid:
        scores[m2i[m]] = -np.inf  # hide already rated movies

    top_idx = np.argsort(scores)[::-1][:n]

    # Pick top liked movies to generate clear explanations
    sorted_valid = sorted(valid.items(), key=_sort_by_value_desc, reverse=True)
    liked_mids = [m for m, _ in sorted_valid[:5]]
    liked_idxs = [m2i[m] for m in liked_mids]
    sim_to_liked = cosine_similarity(tfidf[top_idx], tfidf[liked_idxs])

    rows = []
    for pos, i in enumerate(top_idx):
        row = movies_df.iloc[i]
        best_j = int(np.argmax(sim_to_liked[pos]))
        best_title = movies_df.iloc[liked_idxs[best_j]]["clean_title"]
        best_sim = float(sim_to_liked[pos, best_j])
        display_score = clip_rating(2.5 + 2.5 * float(scores[i]))
        rows.append({
            "movieId": int(row["movieId"]),
            "title": row["title"],
            "genres": row["genres"],
            "score": round(display_score, 3),
            "explanation": f"Matches genres/tags of '{best_title}' (similarity {best_sim:.2f})",
        })
    return pd.DataFrame(rows)


# 3. USER-BASED COLLABORATIVE FILTERING (Mean-Centered Cosine k-NN)

def fit_user_cf_model(
    train_ratings: pd.DataFrame,
    movies: pd.DataFrame,
    k: int = 30,
    shrinkage: float = 10.0,
) -> dict:
    """Compute user-user similarity matrix from mean-centered ratings."""
    R, u2i, i2u, m2i, i2m, _ = build_interaction_matrix(train_ratings)
    R_dense = R.toarray()
    mask = (R_dense > 0).astype(np.float32)

    # Subtract each user's average rating to remove strict/generous rater bias
    user_means = (R_dense.sum(axis=1) / np.maximum(mask.sum(axis=1), 1.0)).astype(np.float32)
    R_centered = (R_dense - user_means[:, None]) * mask

    # Cosine similarity between users + shrinkage for small co-rating overlap
    norms = np.linalg.norm(R_centered, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = R_centered / norms
    raw_sim = normed @ normed.T

    overlap = mask @ mask.T
    user_sim = raw_sim * (overlap / (overlap + shrinkage))
    user_sim[overlap < 2] = 0.0
    np.fill_diagonal(user_sim, 0.0)

    movies_lookup = {
        int(r.movieId): (r.title, r.genres)
        for r in movies[["movieId", "title", "genres"]].itertuples(index=False)
    }

    return {
        "name": f"User-Based CF (k={k})",
        "k": k,
        "shrinkage": shrinkage,
        "global_mean": float(train_ratings["rating"].mean()),
        "R": R,
        "R_centered": R_centered,
        "user_means": user_means,
        "user_sim": user_sim,
        "user_to_idx": u2i,
        "idx_to_user": i2u,
        "movie_to_idx": m2i,
        "idx_to_movie": i2m,
        "movies_lookup": movies_lookup,
    }


def predict_user_cf(model: dict, user_id: int, movie_id: int) -> float:
    """Predict rating using top-k most similar users who rated the target movie."""
    u2i, m2i = model["user_to_idx"], model["movie_to_idx"]
    if user_id not in u2i:
        return model["global_mean"]
    u_idx = u2i[user_id]
    u_mean = float(model["user_means"][u_idx])
    if movie_id not in m2i:
        return u_mean

    m_idx = m2i[movie_id]
    col = model["R"][:, m_idx].toarray().ravel()
    raters = np.where(col > 0)[0]
    if len(raters) == 0:
        return u_mean

    sims = model["user_sim"][u_idx, raters]
    pos = sims > 0
    if not np.any(pos):
        return u_mean

    raters, sims = raters[pos], sims[pos]
    k = model["k"]
    if len(sims) > k:
        top = np.argsort(sims)[-k:]
        raters, sims = raters[top], sims[top]

    centered_ratings = model["R_centered"][raters, m_idx]
    pred = u_mean + float(np.dot(sims, centered_ratings) / (np.sum(np.abs(sims)) + 1e-8))
    return clip_rating(pred)


def _recommend_from_user_sims(
    model: dict, user_sims: np.ndarray, user_mean: float, seen_m_idxs: set, n: int
) -> pd.DataFrame:
    """Internal helper: score all unseen movies using a user's similarity vector."""
    pos_users = np.where(user_sims > 0)[0]
    if len(pos_users) == 0:
        return pd.DataFrame(columns=["movieId", "title", "genres", "score", "explanation"])

    k_pool = min(len(pos_users), max(model["k"] * 2, 60))
    top_u = pos_users[np.argsort(user_sims[pos_users])[-k_pool:]]
    sims_sub = user_sims[top_u]

    sub_centered = model["R_centered"][top_u, :]
    sub_mask = (model["R"][top_u, :].toarray() > 0).astype(np.float32)

    num = sims_sub @ sub_centered
    denom = np.abs(sims_sub) @ sub_mask
    support = sub_mask.sum(axis=0)

    valid = (denom > 1e-6) & (support >= 2)
    preds = np.full(sub_centered.shape[1], -np.inf, dtype=np.float32)
    preds[valid] = np.clip(user_mean + (num[valid] / denom[valid]), 0.5, 5.0)
    for m_idx in seen_m_idxs:
        preds[m_idx] = -np.inf

    top_m = np.argsort(preds)[::-1][:n]
    rows = []
    for m_idx in top_m:
        if preds[m_idx] == -np.inf:
            continue
        mid = model["idx_to_movie"][int(m_idx)]
        title, genres = model["movies_lookup"].get(mid, (f"Movie {mid}", ""))
        rows.append({
            "movieId": mid,
            "title": title,
            "genres": genres,
            "score": round(float(preds[m_idx]), 3),
            "explanation": f"Highly rated by {int(support[m_idx])} similar users (est. {preds[m_idx]:.2f}★)",
        })
    return pd.DataFrame(rows)


def recommend_user_cf(
    model: dict, user_ratings: Dict[int, float], n: int = 10, user_id: int | None = None
) -> pd.DataFrame:
    """Recommend top-N movies for either an existing user_id or custom ratings dict."""
    if user_id is not None and user_id in model["user_to_idx"]:
        u_idx = model["user_to_idx"][user_id]
        seen = set(model["R"][u_idx].indices.tolist())
        return _recommend_from_user_sims(
            model, model["user_sim"][u_idx], float(model["user_means"][u_idx]), seen, n
        )

    m2i = model["movie_to_idx"]
    valid = {m2i[m]: float(r) for m, r in user_ratings.items() if m in m2i}
    if not valid:
        return pd.DataFrame(columns=["movieId", "title", "genres", "score", "explanation"])

    u_mean = float(np.mean(list(valid.values())))
    m_idxs = list(valid.keys())
    vals = np.array([valid[i] for i in m_idxs], dtype=np.float32)
    centered = vals - (model["global_mean"] if np.allclose(vals, u_mean) else u_mean)

    sub_R = model["R_centered"][:, m_idxs]
    overlap = (model["R"][:, m_idxs].toarray() > 0).sum(axis=1)
    dot = sub_R @ centered
    denom = (np.linalg.norm(model["R_centered"], axis=1) + 1e-8) * (np.linalg.norm(centered) + 1e-8)
    user_sims = (dot / denom) * (overlap / (overlap + model["shrinkage"]))
    user_sims[overlap < 1] = 0.0

    return _recommend_from_user_sims(model, user_sims, u_mean, set(m_idxs), n)


# 4. ITEM-BASED COLLABORATIVE FILTERING (Adjusted Cosine k-NN)

def fit_item_cf_model(
    train_ratings: pd.DataFrame,
    movies: pd.DataFrame,
    k: int = 30,
    shrinkage: float = 15.0,
) -> dict:
    """Compute item-item adjusted cosine similarity matrix."""
    R, u2i, i2u, m2i, i2m, _ = build_interaction_matrix(train_ratings)
    R_dense = R.toarray()
    mask = (R_dense > 0).astype(np.float32)

    user_means = (R_dense.sum(axis=1) / np.maximum(mask.sum(axis=1), 1.0)).astype(np.float32)
    item_means = (R_dense.sum(axis=0) / np.maximum(mask.sum(axis=0), 1.0)).astype(np.float32)

    # Adjusted cosine: center ratings by each user's mean before comparing items
    R_adj = csr_matrix(((R_dense - user_means[:, None]) * mask).T)  # shape: (n_items, n_users)
    norms = np.sqrt(np.asarray(R_adj.multiply(R_adj).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    R_norm = R_adj.multiply(1.0 / norms[:, None]).tocsr()

    raw_sim = (R_norm @ R_norm.T).toarray().astype(np.float32)
    mask_T = csr_matrix(mask.T)
    overlap = (mask_T @ mask_T.T).toarray().astype(np.float32)

    item_sim = raw_sim * (overlap / (overlap + shrinkage))
    item_sim[overlap < 2] = 0.0
    np.fill_diagonal(item_sim, 0.0)

    # Keep top-100 positive neighbors per item in a compact sparse matrix (~4 MB instead of 380 MB)
    n_items = item_sim.shape[0]
    top_keep = min(100, n_items - 1)
    rows_sp, cols_sp, data_sp = [], [], []
    for i in range(n_items):
        row = item_sim[i]
        pos = np.where(row > 0)[0]
        if len(pos) > top_keep:
            pos = pos[np.argpartition(row[pos], -top_keep)[-top_keep:]]
        if len(pos) > 0:
            rows_sp.append(np.full(len(pos), i, dtype=np.int32))
            cols_sp.append(pos.astype(np.int32))
            data_sp.append(row[pos].astype(np.float32))
    item_sim_sp = csr_matrix(
        (np.concatenate(data_sp), (np.concatenate(rows_sp), np.concatenate(cols_sp))),
        shape=(n_items, n_items),
        dtype=np.float32,
    )

    movies_lookup = {
        int(r.movieId): (r.title, r.genres)
        for r in movies[["movieId", "title", "genres"]].itertuples(index=False)
    }

    return {
        "name": f"Item-Based CF (k={k})",
        "k": k,
        "shrinkage": shrinkage,
        "global_mean": float(train_ratings["rating"].mean()),
        "R": R,
        "item_sim": item_sim_sp,
        "user_means": user_means,
        "item_means": item_means,
        "user_to_idx": u2i,
        "idx_to_user": i2u,
        "movie_to_idx": m2i,
        "idx_to_movie": i2m,
        "movies_lookup": movies_lookup,
    }


def predict_item_cf(model: dict, user_id: int, movie_id: int) -> float:
    """Predict rating from the user's ratings on top-k most similar movies."""
    u2i, m2i = model["user_to_idx"], model["movie_to_idx"]
    if user_id not in u2i:
        return float(model["item_means"][m2i[movie_id]]) if movie_id in m2i else model["global_mean"]
    u_idx = u2i[user_id]
    u_mean = float(model["user_means"][u_idx])
    if movie_id not in m2i:
        return u_mean

    m_idx = m2i[movie_id]
    u_row = model["R"][u_idx]
    rated_items, rated_vals = u_row.indices, u_row.data
    if len(rated_items) == 0:
        return u_mean

    sims = model["item_sim"][m_idx, rated_items].toarray().ravel()
    pos = sims > 0
    if not np.any(pos):
        return 0.5 * u_mean + 0.5 * float(model["item_means"][m_idx])

    rated_items, rated_vals, sims = rated_items[pos], rated_vals[pos], sims[pos]
    k = model["k"]
    if len(sims) > k:
        top = np.argsort(sims)[-k:]
        rated_items, rated_vals, sims = rated_items[top], rated_vals[top], sims[top]

    b_i = float(model["item_means"][m_idx])
    b_j = model["item_means"][rated_items]
    pred = b_i + float(np.dot(sims, rated_vals - b_j) / (np.sum(np.abs(sims)) + 1e-8))
    return clip_rating(pred)


def recommend_item_cf(model: dict, user_ratings: Dict[int, float], n: int = 10) -> pd.DataFrame:
    """Recommend top-N unseen movies most similar to the user's rated movies."""
    m2i = model["movie_to_idx"]
    valid = {m2i[m]: float(r) for m, r in user_ratings.items() if m in m2i}
    if not valid:
        return pd.DataFrame(columns=["movieId", "title", "genres", "score", "explanation"])

    rated_idxs = np.array(list(valid.keys()), dtype=int)
    rated_vals = np.array([valid[i] for i in rated_idxs], dtype=np.float32)
    u_mean = float(np.mean(rated_vals))

    # Positive similarities between every candidate movie and user's rated movies
    pos_S = np.maximum(model["item_sim"][:, rated_idxs].toarray(), 0.0)
    denom = pos_S.sum(axis=1)
    devs = rated_vals - (model["global_mean"] if np.allclose(rated_vals, u_mean) else u_mean)

    base = 0.5 * u_mean + 0.5 * model["item_means"]
    preds = np.full(pos_S.shape[0], -np.inf, dtype=np.float32)
    valid_mask = denom > 0.05
    preds[valid_mask] = np.clip(base[valid_mask] + (pos_S[valid_mask] @ devs) / (denom[valid_mask] + 0.5), 0.5, 5.0)
    preds[rated_idxs] = -np.inf

    top_m = np.argsort(preds)[::-1][:n]
    rows = []
    for m_idx in top_m:
        if preds[m_idx] == -np.inf:
            continue
        mid = model["idx_to_movie"][int(m_idx)]
        title, genres = model["movies_lookup"].get(mid, (f"Movie {mid}", ""))

        # Explain using the top 2 movies the user rated that influenced this pick
        contrib = pos_S[m_idx] * np.maximum(rated_vals - 2.5, 0.1)
        top_c = np.argsort(contrib)[::-1][:2]
        reasons = []
        for ci in top_c:
            if pos_S[m_idx, ci] > 0:
                src_mid = model["idx_to_movie"][int(rated_idxs[ci])]
                src_title = model["movies_lookup"].get(src_mid, (f"Movie {src_mid}", ""))[0]
                reasons.append(f"'{src_title}' ({rated_vals[ci]:.1f}★)")

        rows.append({
            "movieId": mid,
            "title": title,
            "genres": genres,
            "score": round(float(preds[m_idx]), 3),
            "explanation": f"Because you rated {' & '.join(reasons)}" if reasons else "Similar to your rated movies",
        })
    return pd.DataFrame(rows)


# 5. MATRIX FACTORIZATION (TruncatedSVD)

def fit_svd_model(
    train_ratings: pd.DataFrame,
    movies: pd.DataFrame,
    n_components: int = 30,
    random_state: int = 42,
) -> dict:
    """Factorize residual user-item ratings into latent taste factors using TruncatedSVD."""
    R, u2i, i2u, m2i, i2m, _ = build_interaction_matrix(train_ratings)
    R_dense = R.toarray()
    mask = (R_dense > 0).astype(np.float32)
    global_mean = float(train_ratings["rating"].mean())

    # Regularized user means and item biases
    user_means = ((R_dense.sum(axis=1) + 5.0 * global_mean) / (mask.sum(axis=1) + 5.0)).astype(np.float32)
    item_biases = (
        ((R_dense - user_means[:, None]) * mask).sum(axis=0) / (mask.sum(axis=0) + 10.0)
    ).astype(np.float32)

    # Residual matrix (missing ratings become 0 after removing user/item baselines)
    R_res = (R_dense - (user_means[:, None] + item_biases[None, :])) * mask

    k = min(n_components, min(R_res.shape) - 1)
    svd = TruncatedSVD(n_components=k, random_state=random_state)
    user_factors = svd.fit_transform(R_res).astype(np.float32)
    item_factors = svd.components_.astype(np.float32)

    movies_lookup = {
        int(r.movieId): (r.title, r.genres)
        for r in movies[["movieId", "title", "genres"]].itertuples(index=False)
    }

    return {
        "name": f"SVD (factors={k})",
        "n_components": k,
        "global_mean": global_mean,
        "R": R,
        "user_means": user_means,
        "item_biases": item_biases,
        "user_factors": user_factors,
        "item_factors": item_factors,
        "user_to_idx": u2i,
        "idx_to_user": i2u,
        "movie_to_idx": m2i,
        "idx_to_movie": i2m,
        "movies_lookup": movies_lookup,
    }


def predict_svd(model: dict, user_id: int, movie_id: int) -> float:
    u2i, m2i = model["user_to_idx"], model["movie_to_idx"]
    if user_id not in u2i:
        if movie_id in m2i:
            return clip_rating(model["global_mean"] + float(model["item_biases"][m2i[movie_id]]))
        return model["global_mean"]
    u_idx = u2i[user_id]
    if movie_id not in m2i:
        return clip_rating(float(model["user_means"][u_idx]))
    m_idx = m2i[movie_id]
    pred = (
        float(model["user_means"][u_idx])
        + float(model["item_biases"][m_idx])
        + float(np.dot(model["user_factors"][u_idx], model["item_factors"][:, m_idx]))
    )
    return clip_rating(pred)


def recommend_svd(
    model: dict, user_ratings: Dict[int, float], n: int = 10, user_id: int | None = None
) -> pd.DataFrame:
    """Recommend top-N movies using learned SVD factors (or fold-in for a new user)."""
    if user_id is not None and user_id in model["user_to_idx"]:
        u_idx = model["user_to_idx"][user_id]
        preds = (
            model["user_means"][u_idx]
            + model["item_biases"]
            + (model["user_factors"][u_idx] @ model["item_factors"])
        )
        seen_idxs = set(model["R"][u_idx].indices.tolist())
    else:
        m2i = model["movie_to_idx"]
        valid = {m2i[m]: float(r) for m, r in user_ratings.items() if m in m2i}
        if not valid:
            return pd.DataFrame(columns=["movieId", "title", "genres", "score", "explanation"])
        u_mean = (sum(valid.values()) + 5.0 * model["global_mean"]) / (len(valid) + 5.0)
        res_vec = np.zeros(model["item_factors"].shape[1], dtype=np.float32)
        for m_idx, r in valid.items():
            res_vec[m_idx] = r - (u_mean + model["item_biases"][m_idx])
        # Project new user into latent space
        u_latent = res_vec @ model["item_factors"].T
        preds = u_mean + model["item_biases"] + (u_latent @ model["item_factors"])
        seen_idxs = set(valid.keys())

    preds = np.clip(preds, 0.5, 5.0)
    for m_idx in seen_idxs:
        preds[m_idx] = -np.inf

    top_m = np.argsort(preds)[::-1][:n]
    rows = []
    for m_idx in top_m:
        if preds[m_idx] == -np.inf:
            continue
        mid = model["idx_to_movie"][int(m_idx)]
        title, genres = model["movies_lookup"].get(mid, (f"Movie {mid}", ""))
        rows.append({
            "movieId": mid,
            "title": title,
            "genres": genres,
            "score": round(float(preds[m_idx]), 3),
            "explanation": f"Latent taste-factor match (SVD est. {preds[m_idx]:.2f}★)",
        })
    return pd.DataFrame(rows)


# 6. ADAPTIVE HYBRID RECOMMENDER (Item-CF + SVD + Content-Based)

def predict_hybrid(models: dict, user_id: int, movie_id: int) -> float:
    """Weighted blend of Item-CF (40%), SVD (40%), and Genre Content-Based (20%)."""
    p_item = predict_item_cf(models["item_cf"], user_id, movie_id)
    p_svd = predict_svd(models["svd"], user_id, movie_id)
    p_cont = predict_content(models["content"], user_id, movie_id)
    return clip_rating(0.40 * p_item + 0.40 * p_svd + 0.20 * p_cont)


def recommend_hybrid(
    models: dict, user_ratings: Dict[int, float], n: int = 10, user_id: int | None = None
) -> pd.DataFrame:
    """
    Combine Item-CF, SVD, and Content-Based recommendations.
    Automatically gives more weight to Content-Based for cold-start users (< 5 ratings).
    """
    if not user_ratings:
        return recommend_popularity(models["popularity"], {}, n=n)

    pool = max(n * 4, 40)
    recs_item = recommend_item_cf(models["item_cf"], user_ratings, n=pool)
    recs_svd = recommend_svd(models["svd"], user_ratings, n=pool, user_id=user_id)
    recs_cont = recommend_content(models["content"], user_ratings, n=pool)

    # Cold-start adaptation: rely more on genre content when user has few ratings
    if len(user_ratings) < 5:
        weights = [(recs_item, 0.25, "Item-CF"), (recs_svd, 0.25, "SVD"), (recs_cont, 0.50, "Content")]
    else:
        weights = [(recs_item, 0.40, "Item-CF"), (recs_svd, 0.40, "SVD"), (recs_cont, 0.20, "Content")]

    scores: Dict[int, float] = {}
    meta: Dict[int, tuple] = {}
    sources: Dict[int, List[str]] = {}
    reasons: Dict[int, str] = {}

    for df, w, label in weights:
        if df is None or df.empty:
            continue
        for r in df.itertuples(index=False):
            mid = int(r.movieId)
            scores[mid] = scores.get(mid, 0.0) + w * float(r.score)
            meta[mid] = (r.title, r.genres)
            sources.setdefault(mid, []).append(label)
            if mid not in reasons or label == "Item-CF":
                reasons[mid] = r.explanation

    ranked = sorted(scores.items(), key=_sort_by_value_desc, reverse=True)[:n]
    rows = []
    for mid, sc in ranked:
        title, genres = meta[mid]
        rows.append({
            "movieId": mid,
            "title": title,
            "genres": genres,
            "score": round(float(sc), 3),
            "explanation": f"[{' + '.join(sources[mid])}] {reasons[mid]}",
        })
    return pd.DataFrame(rows)
