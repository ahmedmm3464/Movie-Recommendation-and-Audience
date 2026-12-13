"""
End-to-end training, tuning, evaluation, and artifact export script.

Run from the project root:
    python -m src.train_pipeline
"""
from __future__ import annotations

from pathlib import Path
import time

import joblib
import pandas as pd

from src.clustering import fit_audience_clusters
from src.data_prep import (
    build_interaction_matrix,
    chronological_per_user_split,
    clean_and_enrich_data,
    compute_movie_stats,
    load_raw_data,
)
from src.evaluation import (
    analyze_cold_start_errors,
    evaluate_ranking_and_diversity,
    evaluate_rating_predictions,
    tune_hyperparameters,
)
from src.models import (
    fit_content_model,
    fit_item_cf_model,
    fit_popularity_model,
    fit_svd_model,
    fit_user_cf_model,
    get_user_ratings_dict,
    predict_content,
    predict_hybrid,
    predict_item_cf,
    predict_popularity,
    predict_svd,
    predict_user_cf,
    recommend_content,
    recommend_hybrid,
    recommend_item_cf,
    recommend_popularity,
    recommend_svd,
    recommend_user_cf,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def run_training_pipeline() -> dict:
    t0 = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading and cleaning MovieLens ml-latest-small dataset...")
    raw = load_raw_data()
    movies, ratings, tags, cleaning_report = clean_and_enrich_data(raw)
    _, _, _, _, _, sparsity = build_interaction_matrix(ratings)
    cleaning_report["sparsity_pct"] = round(sparsity * 100.0, 2)
    print(f"   Cleaned: {len(ratings):,} ratings | {ratings['userId'].nunique()} users | "
          f"{len(movies):,} movies | Sparsity: {cleaning_report['sparsity_pct']}%")

    print("2. Creating leakage-safe per-user 80/20 chronological split...")
    train_df, test_df = chronological_per_user_split(ratings, test_ratio=0.2)
    print(f"   Train: {len(train_df):,} ratings | Test: {len(test_df):,} ratings")

    print("3. Tuning hyperparameters (User-CF k, Item-CF k, SVD n_components)...")
    tuning_results = tune_hyperparameters(train_df, test_df, movies)
    best_ucf_k = int(tuning_results["user_cf"].sort_values("RMSE").iloc[0]["k"])
    best_icf_k = int(tuning_results["item_cf"].sort_values("RMSE").iloc[0]["k"])
    best_svd_k = int(tuning_results["svd"].sort_values("RMSE").iloc[0]["n_components"])
    print(f"   Best params -> User-CF k={best_ucf_k}, Item-CF k={best_icf_k}, SVD factors={best_svd_k}")

    print("4. Training evaluation models on train split & computing metrics...")
    eval_models = {
        "popularity": fit_popularity_model(train_df, movies),
        "content": fit_content_model(train_df, movies),
        "user_cf": fit_user_cf_model(train_df, movies, k=best_ucf_k),
        "item_cf": fit_item_cf_model(train_df, movies, k=best_icf_k),
        "svd": fit_svd_model(train_df, movies, n_components=best_svd_k),
    }

    # Pre-cache train ratings dict per user for fast ranking evaluation
    train_user_ratings = {
        int(uid): dict(zip(grp["movieId"].astype(int), grp["rating"].astype(float)))
        for uid, grp in train_df.groupby("userId")
    }

    model_specs = [
        (
            "Popularity Baseline",
            lambda u, m: predict_popularity(eval_models["popularity"], u, m),
            lambda u, k: recommend_popularity(eval_models["popularity"], train_user_ratings.get(u, {}), n=k),
        ),
        (
            "Genre Content-Based",
            lambda u, m: predict_content(eval_models["content"], u, m),
            lambda u, k: recommend_content(eval_models["content"], train_user_ratings.get(u, {}), n=k),
        ),
        (
            f"User-Based CF (k={best_ucf_k})",
            lambda u, m: predict_user_cf(eval_models["user_cf"], u, m),
            lambda u, k: recommend_user_cf(eval_models["user_cf"], train_user_ratings.get(u, {}), n=k, user_id=u),
        ),
        (
            f"Item-Based CF (k={best_icf_k})",
            lambda u, m: predict_item_cf(eval_models["item_cf"], u, m),
            lambda u, k: recommend_item_cf(eval_models["item_cf"], train_user_ratings.get(u, {}), n=k),
        ),
        (
            f"SVD Matrix Factorization (f={best_svd_k})",
            lambda u, m: predict_svd(eval_models["svd"], u, m),
            lambda u, k: recommend_svd(eval_models["svd"], train_user_ratings.get(u, {}), n=k, user_id=u),
        ),
        (
            "Hybrid (Item-CF + SVD + Content)",
            lambda u, m: predict_hybrid(eval_models, u, m),
            lambda u, k: recommend_hybrid(eval_models, train_user_ratings.get(u, {}), n=k, user_id=u),
        ),
    ]

    comparison_rows = []
    for label, pred_fn, rec_fn in model_specs:
        r_metrics = evaluate_rating_predictions(test_df, pred_fn)
        rank_metrics = evaluate_ranking_and_diversity(
            train_df, test_df, movies, rec_fn, k=10, max_users=150
        )
        row = {"Model": label, **r_metrics, **rank_metrics}
        comparison_rows.append(row)
        print(f"   {label:40s} | RMSE={row['RMSE']:.4f} | MAE={row['MAE']:.4f} | "
              f"P@10={row['Precision@10']:.4f} | NDCG@10={row['NDCG@10']:.4f} | "
              f"ILD={row['Diversity_ILD']:.3f} | Cov={row['Coverage_pct']:.1f}%")

    comparison_df = pd.DataFrame(comparison_rows)

    print("5. Running cold-start & long-tail error analysis...")
    cold_start_df = analyze_cold_start_errors(
        train_df,
        test_df,
        {
            "Popularity": lambda u, m: predict_popularity(eval_models["popularity"], u, m),
            "Content": lambda u, m: predict_content(eval_models["content"], u, m),
            "UserCF": lambda u, m: predict_user_cf(eval_models["user_cf"], u, m),
            "ItemCF": lambda u, m: predict_item_cf(eval_models["item_cf"], u, m),
            "SVD": lambda u, m: predict_svd(eval_models["svd"], u, m),
            "Hybrid": lambda u, m: predict_hybrid(eval_models, u, m),
        },
    )

    print("6. Fitting Audience Mining user clustering (K-Means + PCA)...")
    cluster_model = fit_audience_clusters(ratings, movies, n_clusters=5, pca_components=8)
    print(f"   Clusters fitted (K=5, Silhouette={cluster_model['silhouette']})")

    print("7. Retraining final production models on full cleaned dataset...")
    movies_enriched = compute_movie_stats(movies, ratings)
    prod_models = {
        "popularity": fit_popularity_model(ratings, movies_enriched),
        "content": fit_content_model(ratings, movies_enriched),
        "user_cf": fit_user_cf_model(ratings, movies_enriched, k=best_ucf_k),
        "item_cf": fit_item_cf_model(ratings, movies_enriched, k=best_icf_k),
        "svd": fit_svd_model(ratings, movies_enriched, n_components=best_svd_k),
    }

    # Save CSV reports
    comparison_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    cold_start_df.to_csv(REPORTS_DIR / "cold_start_analysis.csv", index=False)
    cluster_model["summary_df"].to_csv(REPORTS_DIR / "audience_clusters.csv", index=False)
    cluster_model["eval_df"].to_csv(REPORTS_DIR / "clustering_evaluation.csv", index=False)
    for name, df in tuning_results.items():
        df.to_csv(REPORTS_DIR / f"tuning_{name}.csv", index=False)

    artifacts = {
        "cleaning_report": cleaning_report,
        "best_params": {
            "user_cf_k": best_ucf_k,
            "item_cf_k": best_icf_k,
            "svd_components": best_svd_k,
        },
        "movies": movies_enriched,
        "ratings": ratings[["userId", "movieId", "rating", "timestamp", "rating_year"]],
        "models": prod_models,
        "cluster_model": cluster_model,
        "comparison_df": comparison_df,
        "cold_start_df": cold_start_df,
        "tuning_results": tuning_results,
    }

    out_path = MODELS_DIR / "artifacts.joblib"
    joblib.dump(artifacts, out_path, compress=3)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"8. Saved trained artifacts to {out_path} ({size_mb:.2f} MB) in {time.time() - t0:.1f}s.")
    return artifacts


if __name__ == "__main__":
    run_training_pipeline()
