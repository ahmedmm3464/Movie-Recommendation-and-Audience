"""
Audience Mining: User Preference Clustering (Requirement 33).

Simple functional pipeline:
  1. build_user_preference_features(ratings, movies) -> user x (genre affinities + behavior stats)
  2. evaluate_clustering_options(X_scaled, k_range) -> compares Full vs PCA & K-Means vs Hierarchical
  3. fit_audience_clusters(ratings, movies, n_clusters) -> dict with scaler, PCA, KMeans, and personas
  4. predict_user_cluster(cluster_model, user_ratings, movies) -> assigns a persona to any custom user
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data_prep import build_genre_matrix, compute_user_stats


def build_user_preference_features(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Create one feature row per user containing:
      - Normalized genre watch share (fraction of the user's ratings in each genre)
      - User rating behavior: rating_mean, rating_std, log_rating_count, high_rating_ratio
    """
    genre_df, genres = build_genre_matrix(movies)
    merged = ratings[["userId", "movieId", "rating"]].merge(
        genre_df, left_on="movieId", right_index=True, how="inner"
    )

    # Weight each genre interaction by whether the user liked it (rating / 5.0)
    weighted = merged[genres].multiply(merged["rating"] / 5.0, axis=0)
    weighted["userId"] = merged["userId"].values

    user_genre_sum = weighted.groupby("userId")[genres].sum()
    row_totals = user_genre_sum.sum(axis=1).replace(0, 1.0)
    user_genre_share = user_genre_sum.div(row_totals, axis=0)

    # Add simple behavioral features
    u_stats = compute_user_stats(ratings).set_index("userId")
    features = user_genre_share.join(
        u_stats[["rating_mean", "rating_std", "rating_count", "high_rating_ratio"]],
        how="inner",
    )
    features["log_rating_count"] = np.log1p(features["rating_count"])
    feature_cols = genres + ["rating_mean", "rating_std", "log_rating_count", "high_rating_ratio"]
    return features[feature_cols].fillna(0.0), genres


def evaluate_clustering_options(
    X_scaled: np.ndarray,
    k_range: range = range(2, 10),
    pca_components: int = 8,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compare:
      1) K-Means across K = 2..9 on Full scaled features vs PCA-reduced features
      2) K-Means vs Hierarchical (Agglomerative) clustering
    """
    pca = PCA(n_components=min(pca_components, X_scaled.shape[1]), random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)

    kmeans_rows = []
    for k in k_range:
        km_full = KMeans(n_clusters=k, random_state=random_state, n_init=15)
        labels_full = km_full.fit_predict(X_scaled)

        km_pca = KMeans(n_clusters=k, random_state=random_state, n_init=15)
        labels_pca = km_pca.fit_predict(X_pca)

        agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels_agg = agg.fit_predict(X_pca)

        kmeans_rows.append({
            "k": k,
            "inertia_full": round(float(km_full.inertia_), 2),
            "silhouette_full": round(float(silhouette_score(X_scaled, labels_full)), 4),
            "db_index_full": round(float(davies_bouldin_score(X_scaled, labels_full)), 4),
            "inertia_pca": round(float(km_pca.inertia_), 2),
            "silhouette_pca": round(float(silhouette_score(X_pca, labels_pca)), 4),
            "db_index_pca": round(float(davies_bouldin_score(X_pca, labels_pca)), 4),
            "silhouette_hierarchical_pca": round(float(silhouette_score(X_pca, labels_agg)), 4),
        })

    pca_variance_df = pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(X_pca.shape[1])],
        "explained_variance_ratio": pca.explained_variance_ratio_.round(4),
        "cumulative_variance": np.cumsum(pca.explained_variance_ratio_).round(4),
    })
    return pd.DataFrame(kmeans_rows), pca_variance_df


def _name_cluster_persona(cluster_profile: pd.Series, overall_mean: pd.Series, genres: List[str], cid: int) -> Tuple[str, str]:
    """Generate a clear, data-driven persona name & explanation from top lifted genres and behavior."""
    # Lift = how much more this cluster watches a genre compared to the average user
    lift = (cluster_profile[genres] - overall_mean[genres]).sort_values(ascending=False)
    top_genres = [g for g in lift.index[:3] if lift[g] > 0.005]
    if not top_genres:
        top_genres = cluster_profile[genres].sort_values(ascending=False).index[:2].tolist()

    avg_r = float(cluster_profile["rating_mean"])
    avg_cnt = float(np.expm1(cluster_profile["log_rating_count"]))

    if avg_cnt >= 180:
        activity_tag = "Power Cinephiles"
    elif avg_r >= 3.95:
        activity_tag = "Enthusiastic Fans"
    elif avg_r <= 3.35:
        activity_tag = "Selective Critics"
    else:
        activity_tag = "Viewers"

    genre_label = " & ".join(top_genres[:2])
    name = f"{genre_label} {activity_tag}"
    desc = (
        f"Cluster {cid}: Strong affinity for {', '.join(top_genres[:3])}. "
        f"Averages {avg_r:.2f}★ across ~{int(round(avg_cnt))} rated movies."
    )
    return name, desc


def fit_audience_clusters(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    n_clusters: int = 5,
    pca_components: int = 8,
    random_state: int = 42,
) -> dict:
    """
    Fit StandardScaler + PCA + K-Means on user preference profiles and
    produce 2D coordinates and human-readable audience personas.
    """
    features_df, genres = build_user_preference_features(ratings, movies)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features_df.values)

    eval_df, pca_var_df = evaluate_clustering_options(
        X_scaled, k_range=range(2, 10), pca_components=pca_components, random_state=random_state
    )

    pca = PCA(n_components=min(pca_components, X_scaled.shape[1]), random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
    labels = kmeans.fit_predict(X_pca)

    # 2D projection for interactive visualization
    pca_2d = PCA(n_components=2, random_state=random_state)
    coords_2d = pca_2d.fit_transform(X_scaled)

    clustered_df = features_df.copy()
    clustered_df["cluster"] = labels
    clustered_df["pc1"] = coords_2d[:, 0]
    clustered_df["pc2"] = coords_2d[:, 1]
    clustered_df["rating_count"] = np.round(np.expm1(clustered_df["log_rating_count"])).astype(int)

    overall_mean = features_df.mean()
    cluster_means = clustered_df.groupby("cluster")[features_df.columns].mean()

    personas = {}
    summary_rows = []
    for cid in sorted(cluster_means.index):
        prof = cluster_means.loc[cid]
        name, desc = _name_cluster_persona(prof, overall_mean, genres, int(cid))
        personas[int(cid)] = {"name": name, "description": desc}
        lift = (prof[genres] - overall_mean[genres]).sort_values(ascending=False)
        top3 = ", ".join(lift.index[:3].tolist())
        size = int((clustered_df["cluster"] == cid).sum())
        summary_rows.append({
            "cluster": int(cid),
            "persona": name,
            "users": size,
            "share_pct": round(100.0 * size / len(clustered_df), 1),
            "avg_rating": round(float(prof["rating_mean"]), 2),
            "avg_movies_rated": int(round(float(np.expm1(prof["log_rating_count"])))),
            "distinctive_genres": top3,
            "description": desc,
        })

    persona_name_map = {int(cid): info["name"] for cid, info in personas.items()}
    clustered_df["persona"] = clustered_df["cluster"].map(persona_name_map)
    summary_df = pd.DataFrame(summary_rows)

    return {
        "n_clusters": n_clusters,
        "genres": genres,
        "feature_cols": list(features_df.columns),
        "scaler": scaler,
        "pca": pca,
        "pca_2d": pca_2d,
        "kmeans": kmeans,
        "clustered_users": clustered_df.reset_index(),
        "cluster_means": cluster_means,
        "personas": personas,
        "summary_df": summary_df,
        "eval_df": eval_df,
        "pca_var_df": pca_var_df,
        "silhouette": round(float(silhouette_score(X_pca, labels)), 4),
    }


def predict_user_cluster(
    cluster_model: dict,
    user_ratings: Dict[int, float],
    movies: pd.DataFrame,
) -> dict:
    """Assign an audience persona to a custom user based on the movies they rated."""
    genres = cluster_model["genres"]
    genre_df, _ = build_genre_matrix(movies, genres=genres)

    vec = np.zeros(len(genres), dtype=np.float64)
    vals = []
    for mid, rating in user_ratings.items():
        if mid in genre_df.index:
            vec += genre_df.loc[mid].values * (float(rating) / 5.0)
            vals.append(float(rating))

    if not vals:
        return {
            "cluster": -1,
            "persona": "New Cold-Start Viewer",
            "description": "Rate at least 1 movie to discover your audience persona.",
            "top_genres": [],
            "pc1": 0.0,
            "pc2": 0.0,
        }

    total = vec.sum()
    if total > 0:
        vec = vec / total

    rating_mean = float(np.mean(vals))
    rating_std = float(np.std(vals)) if len(vals) > 1 else 0.5
    log_count = float(np.log1p(len(vals)))
    high_ratio = float(np.mean([1.0 if v >= 4.0 else 0.0 for v in vals]))

    raw_row = np.concatenate([vec, [rating_mean, rating_std, log_count, high_ratio]]).reshape(1, -1)
    scaled = cluster_model["scaler"].transform(raw_row)
    pca_vec = cluster_model["pca"].transform(scaled)
    cid = int(cluster_model["kmeans"].predict(pca_vec)[0])
    coords_2d = cluster_model["pca_2d"].transform(scaled)[0]

    top_genre_idxs = np.argsort(vec)[::-1][:3]
    top_genres = [genres[i] for i in top_genre_idxs if vec[i] > 0]

    return {
        "cluster": cid,
        "persona": cluster_model["personas"][cid]["name"],
        "description": cluster_model["personas"][cid]["description"],
        "top_genres": top_genres,
        "pc1": float(coords_2d[0]),
        "pc2": float(coords_2d[1]),
    }
