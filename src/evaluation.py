"""
Evaluation, Hyperparameter Tuning, Diversity, Novelty, and Cold-Start Analysis
(Requirements 34 & 35).

Simple, transparent functions for:
  - Rating prediction accuracy: RMSE, MAE
  - Top-K Ranking quality: Precision@K, Recall@K, NDCG@K, HitRate@K
  - Beyond-accuracy metrics: Catalog Coverage, Intra-List Diversity (ILD), Novelty
  - Hyperparameter tuning for User-CF (k), Item-CF (k), and SVD (n_components)
  - Cold-start analysis (by user activity bucket and item popularity bucket)
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_distances

from src.data_prep import build_genre_matrix
from src.models import (
    fit_item_cf_model,
    fit_svd_model,
    fit_user_cf_model,
    predict_item_cf,
    predict_svd,
    predict_user_cf,
)


def evaluate_rating_predictions(
    test_ratings: pd.DataFrame,
    predict_fn: Callable[[int, int], float],
) -> Dict[str, float]:
    """Compute RMSE and MAE on held-out test ratings."""
    y_true = test_ratings["rating"].values.astype(np.float64)
    y_pred = np.array(
        [
            predict_fn(int(u), int(m))
            for u, m in zip(test_ratings["userId"].values, test_ratings["movieId"].values)
        ],
        dtype=np.float64,
    )
    errors = y_true - y_pred
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))
    return {"RMSE": round(rmse, 4), "MAE": round(mae, 4)}


def _ndcg_at_k(recommended: List[int], relevant: set, k: int) -> float:
    dcg = 0.0
    for rank, mid in enumerate(recommended[:k], start=1):
        if mid in relevant:
            dcg += 1.0 / np.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal_hits + 1))
    return float(dcg / idcg)


def evaluate_ranking_and_diversity(
    train_ratings: pd.DataFrame,
    test_ratings: pd.DataFrame,
    movies: pd.DataFrame,
    recommend_for_user_fn: Callable[[int, int], pd.DataFrame],
    k: int = 10,
    relevance_threshold: float = 4.0,
    max_users: int = 150,
    random_state: int = 42,
) -> Dict[str, float]:
    """
    Evaluate Top-K ranking quality (Precision@K, Recall@K, NDCG@K, HitRate@K)
    plus Catalog Coverage, Intra-List Diversity (ILD), and Novelty.
    """
    # Build held-out relevant items per user (movies rated >= 4.0 in test set)
    rel_df = test_ratings[test_ratings["rating"] >= relevance_threshold]
    user_relevant = rel_df.groupby("userId")["movieId"].apply(set).to_dict()

    eval_users = sorted(user_relevant.keys())
    if len(eval_users) > max_users:
        rng = np.random.default_rng(random_state)
        eval_users = sorted(rng.choice(eval_users, size=max_users, replace=False).tolist())

    # Precompute genre matrix for Intra-List Diversity (cosine distance between genres)
    genre_df, _ = build_genre_matrix(movies)
    genre_lookup = {int(mid): genre_df.loc[mid].values for mid in genre_df.index}

    # Precompute item popularity probabilities for Novelty (-log2(p(item)))
    total_train_users = max(train_ratings["userId"].nunique(), 1)
    item_pop = (train_ratings.groupby("movieId")["userId"].nunique() / total_train_users).to_dict()
    total_catalog = max(movies["movieId"].nunique(), 1)

    precisions, recalls, ndcgs, hits, ilds, novelties = [], [], [], [], [], []
    all_recommended = set()

    for uid in eval_users:
        relevant = user_relevant[uid]
        recs_df = recommend_for_user_fn(int(uid), k)
        if recs_df is None or recs_df.empty:
            rec_ids = []
        else:
            rec_ids = [int(m) for m in recs_df["movieId"].tolist()[:k]]

        all_recommended.update(rec_ids)
        n_hit = len(set(rec_ids).intersection(relevant))
        precisions.append(n_hit / k)
        recalls.append(n_hit / len(relevant))
        ndcgs.append(_ndcg_at_k(rec_ids, relevant, k))
        hits.append(1.0 if n_hit > 0 else 0.0)

        # Intra-List Diversity: average pairwise genre cosine distance within Top-K
        vecs = [genre_lookup[m] for m in rec_ids if m in genre_lookup]
        if len(vecs) >= 2:
            dists = cosine_distances(np.vstack(vecs))
            upper = dists[np.triu_indices(len(vecs), k=1)]
            ilds.append(float(np.mean(upper)))

        # Novelty: average self-information -log2(p(i))
        if rec_ids:
            nov = [
                -np.log2(max(item_pop.get(m, 1.0 / total_train_users), 1e-6))
                for m in rec_ids
            ]
            novelties.append(float(np.mean(nov)))

    return {
        f"Precision@{k}": round(float(np.mean(precisions)), 4),
        f"Recall@{k}": round(float(np.mean(recalls)), 4),
        f"NDCG@{k}": round(float(np.mean(ndcgs)), 4),
        f"HitRate@{k}": round(float(np.mean(hits)), 4),
        "Coverage_pct": round(100.0 * len(all_recommended) / total_catalog, 2),
        "Diversity_ILD": round(float(np.mean(ilds)) if ilds else 0.0, 4),
        "Novelty": round(float(np.mean(novelties)) if novelties else 0.0, 3),
    }


def tune_hyperparameters(
    train_ratings: pd.DataFrame,
    test_ratings: pd.DataFrame,
    movies: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    """
    Tune key hyperparameters on held-out ratings:
      - User-CF: k in [10, 20, 30, 50]
      - Item-CF: k in [10, 20, 30, 50]
      - SVD: n_components in [10, 20, 30, 50, 75]
    """
    # Fit similarity matrices once for User-CF and Item-CF, then vary k
    ucf_base = fit_user_cf_model(train_ratings, movies, k=30)
    ucf_rows = []
    for k in [10, 20, 30, 50]:
        ucf_base["k"] = k
        def _pred_ucf(u: int, m: int) -> float:
            return predict_user_cf(ucf_base, u, m)
        res = evaluate_rating_predictions(test_ratings, _pred_ucf)
        ucf_rows.append({"k": k, **res})

    icf_base = fit_item_cf_model(train_ratings, movies, k=30)
    icf_rows = []
    for k in [10, 20, 30, 50]:
        icf_base["k"] = k
        def _pred_icf(u: int, m: int) -> float:
            return predict_item_cf(icf_base, u, m)
        res = evaluate_rating_predictions(test_ratings, _pred_icf)
        icf_rows.append({"k": k, **res})

    svd_rows = []
    for n_comp in [10, 20, 30, 50, 75]:
        svd_m = fit_svd_model(train_ratings, movies, n_components=n_comp)
        def _pred_svd(u: int, m: int) -> float:
            return predict_svd(svd_m, u, m)
        res = evaluate_rating_predictions(test_ratings, _pred_svd)
        svd_rows.append({"n_components": n_comp, **res})

    return {
        "user_cf": pd.DataFrame(ucf_rows),
        "item_cf": pd.DataFrame(icf_rows),
        "svd": pd.DataFrame(svd_rows),
    }


def analyze_cold_start_errors(
    train_ratings: pd.DataFrame,
    test_ratings: pd.DataFrame,
    predict_fns: Dict[str, Callable[[int, int], float]],
) -> pd.DataFrame:
    """
    Slice RMSE by item popularity in the training set:
      - Cold Items (0 train ratings)
      - Long-Tail Items (1-9 train ratings)
      - Warm Items (10-49 train ratings)
      - Popular Head Items (50+ train ratings)
    """
    item_counts = train_ratings.groupby("movieId").size().to_dict()
    df = test_ratings[["userId", "movieId", "rating"]].copy()
    df["train_item_count"] = df["movieId"].map(item_counts).fillna(0).astype(int)

    def bucket(c: int) -> str:
        if c == 0:
            return "Cold (0 train ratings)"
        if c < 10:
            return "Long-Tail (1-9)"
        if c < 50:
            return "Warm (10-49)"
        return "Popular (50+)"

    df["item_bucket"] = df["train_item_count"].apply(bucket)
    order = ["Cold (0 train ratings)", "Long-Tail (1-9)", "Warm (10-49)", "Popular (50+)"]

    rows = []
    for b in order:
        sub = df[df["item_bucket"] == b]
        if sub.empty:
            continue
        row = {"item_bucket": b, "test_interactions": len(sub)}
        for model_name, fn in predict_fns.items():
            preds = np.array([fn(int(u), int(m)) for u, m in zip(sub["userId"], sub["movieId"])])
            row[f"{model_name}_RMSE"] = round(float(np.sqrt(np.mean((sub["rating"].values - preds) ** 2))), 4)
        rows.append(row)
    return pd.DataFrame(rows)
