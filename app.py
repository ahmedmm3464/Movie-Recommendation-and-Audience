"""
Netflix-Style Interactive Web Application — Project 5: Movie Recommendation & Audience Mining (AIE323)

Run locally:
    streamlit run app.py
"""
from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, Optional

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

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

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_PATH = PROJECT_ROOT / "models" / "artifacts.joblib"
DATA_DIR = PROJECT_ROOT / "data" / "ml-latest-small"

st.set_page_config(
    page_title="NETMINE — Movie Recommender & Audience Mining",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Authentic Netflix Dark Theme CSS
st.markdown(
    """
    <style>
    /* Global Netflix dark background */
    .stApp {
        background-color: #141414;
        color: #ffffff;
    }
    section[data-testid="stSidebar"] {
        background-color: #0b0b0b !important;
        border-right: 1px solid #262626;
    }
    /* Netflix Brand Top Bar */
    .nf-navbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.4rem 0 0.9rem 0;
        border-bottom: 1px solid #262626;
        margin-bottom: 1.1rem;
    }
    .nf-logo {
        font-family: 'Arial Black', 'Helvetica Neue', sans-serif;
        font-size: 2.1rem;
        font-weight: 900;
        color: #E50914;
        letter-spacing: 0.08em;
        text-shadow: 0 2px 12px rgba(229, 9, 20, 0.35);
    }
    .nf-tagline {
        font-size: 0.85rem;
        color: #b3b3b3;
        letter-spacing: 0.04em;
    }
    /* Netflix Hero Spotlight Card */
    .nf-hero {
        display: flex;
        gap: 1.6rem;
        align-items: center;
        background: linear-gradient(100deg, #000000 0%, #1c1c1c 60%, #2b0709 100%);
        border: 1px solid #2c2c2c;
        border-left: 5px solid #E50914;
        border-radius: 10px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.25rem;
    }
    .nf-hero-poster {
        width: 145px;
        min-width: 145px;
        aspect-ratio: 2 / 3;
        border-radius: 6px;
        overflow: hidden;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.75);
        background: #222;
    }
    .nf-hero-poster img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
    }
    .nf-badge-top {
        display: inline-block;
        background: #E50914;
        color: #ffffff;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        padding: 3px 8px;
        border-radius: 3px;
        text-transform: uppercase;
        margin-bottom: 0.45rem;
    }
    .nf-match {
        color: #46d369;
        font-weight: 800;
        font-size: 0.92rem;
        margin-right: 10px;
    }
    .nf-hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0.15rem 0 0.45rem 0;
        line-height: 1.15;
    }
    .nf-hero-reason {
        color: #d4d4d4;
        font-size: 0.94rem;
        margin-top: 0.45rem;
        line-height: 1.4;
    }
    /* Netflix Poster Tile Card */
    .nf-card {
        background: #181818;
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid #262626;
        transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        margin-bottom: 0.45rem;
    }
    .nf-card:hover {
        transform: scale(1.04);
        box-shadow: 0 14px 28px rgba(0, 0, 0, 0.75);
        border-color: #E50914;
        z-index: 10;
    }
    .nf-poster {
        position: relative;
        width: 100%;
        aspect-ratio: 2 / 3;
        background: #222222;
        overflow: hidden;
    }
    .nf-poster img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
    }
    .nf-poster-fallback {
        width: 100%;
        height: 100%;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 0.9rem;
        background: linear-gradient(160deg, #2b0709 0%, #181818 65%, #0d0d0d 100%);
        color: #e5e5e5;
    }
    .nf-top10 {
        position: absolute;
        top: 8px;
        left: 8px;
        background: #E50914;
        color: #ffffff;
        font-size: 0.70rem;
        font-weight: 800;
        padding: 2px 7px;
        border-radius: 3px;
        letter-spacing: 0.04em;
    }
    .nf-score-pill {
        position: absolute;
        bottom: 8px;
        right: 8px;
        background: rgba(0, 0, 0, 0.85);
        color: #46d369;
        font-size: 0.76rem;
        font-weight: 800;
        padding: 2px 7px;
        border-radius: 4px;
        border: 1px solid rgba(70, 211, 105, 0.45);
    }
    .nf-card-info {
        padding: 0.6rem 0.65rem 0.7rem 0.65rem;
    }
    .nf-card-title {
        font-size: 0.88rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.25;
        min-height: 2.2rem;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        margin-bottom: 0.3rem;
    }
    .nf-genre {
        display: inline-block;
        background: #2a2a2a;
        color: #d4d4d4;
        font-size: 0.66rem;
        padding: 2px 6px;
        border-radius: 3px;
        margin-right: 3px;
        margin-bottom: 3px;
    }
    .nf-reason {
        font-size: 0.72rem;
        color: #9e9e9e;
        margin-top: 0.3rem;
        line-height: 1.25;
        min-height: 1.9rem;
    }
    .nf-row-heading {
        font-size: 1.25rem;
        font-weight: 800;
        color: #ffffff;
        margin: 1.1rem 0 0.55rem 0;
        letter-spacing: -0.01em;
    }
    .nf-persona-strip {
        background: #1f1f1f;
        border-left: 4px solid #E50914;
        border-radius: 6px;
        padding: 0.75rem 1.05rem;
        margin: 0.6rem 0 1.0rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained recommendation models...")
def load_artifacts() -> dict:
    if not ARTIFACTS_PATH.exists():
        st.error(
            f"Trained model artifacts not found at `{ARTIFACTS_PATH}`. "
            "Run `python -m src.train_pipeline` first."
        )
        st.stop()
    return joblib.load(ARTIFACTS_PATH)


@st.cache_resource
def load_imdb_map() -> Dict[int, str]:
    return load_imdb_lookup(DATA_DIR)


@st.cache_data(ttl=86400, show_spinner=False)
def get_cached_posters(movie_tuples: tuple) -> Dict[int, Optional[str]]:
    return fetch_posters_batch(list(movie_tuples))


def score_to_match_pct(score: float, is_similarity: bool = False) -> int:
    """Convert predicted star score (0.5-5.0) or cosine similarity (0-1) into a Netflix % Match."""
    if is_similarity:
        return int(min(99, max(65, round(60 + score * 39))))
    return int(min(99, max(60, round(50 + (score / 5.0) * 49))))


def render_netflix_card(
    rank: int,
    title: str,
    genres: str,
    score: float,
    explanation: str,
    poster_url: Optional[str],
    is_similarity: bool = False,
) -> str:
    safe_title = html.escape(str(title))
    safe_reason = html.escape(str(explanation))
    match_pct = score_to_match_pct(score, is_similarity=is_similarity)
    genre_tags = [g for g in str(genres).split("|") if g and g != "(no genres listed)"][:3]
    pills = "".join(f"<span class='nf-genre'>{html.escape(g)}</span>" for g in genre_tags)

    if poster_url:
        img_html = f"<img src='{html.escape(poster_url)}' alt='{safe_title}' loading='lazy'/>"
    else:
        img_html = (
            f"<div class='nf-poster-fallback'>"
            f"<div style='font-size:2.2rem;color:#E50914;margin-bottom:0.35rem;'>▶</div>"
            f"<div style='font-weight:700;font-size:0.86rem;'>{safe_title}</div>"
            f"</div>"
        )

    return f"""
    <div class="nf-card">
        <div class="nf-poster">
            {img_html}
            <div class="nf-top10">TOP {rank}</div>
            <div class="nf-score-pill">{match_pct}% Match</div>
        </div>
        <div class="nf-card-info">
            <div class="nf-card-title" title="{safe_title}">{safe_title}</div>
            <div>{pills}</div>
            <div class="nf-reason">{safe_reason}</div>
        </div>
    </div>
    """


def filter_by_genres(recs: pd.DataFrame, selected_genres: list) -> pd.DataFrame:
    """Keep only movies that contain at least one of the selected genres."""
    if not selected_genres:
        return recs
    keep_rows = []
    for gstr in recs["genres"]:
        movie_genres = str(gstr).split("|")
        matched = any(g in movie_genres for g in selected_genres)
        keep_rows.append(matched)
    return recs[keep_rows]


def get_top_rated_movie_id(user_ratings: Dict[int, float]) -> int:
    """Return the movieId with the highest rating from a user's ratings dict."""
    best_mid = -1
    best_rating = -1.0
    for mid, rating in user_ratings.items():
        if rating > best_rating:
            best_rating = rating
            best_mid = mid
    return best_mid


def run_selected_model(
    model_choice: str,
    models: dict,
    user_ratings: Dict[int, float],
    n: int,
    user_id: int | None = None,
) -> pd.DataFrame:
    if model_choice == "Hybrid (Item-CF + SVD + Content)":
        return recommend_hybrid(models, user_ratings, n=n, user_id=user_id)
    if model_choice == "Item-Based CF":
        return recommend_item_cf(models["item_cf"], user_ratings, n=n)
    if model_choice == "User-Based CF":
        return recommend_user_cf(models["user_cf"], user_ratings, n=n, user_id=user_id)
    if model_choice == "SVD Matrix Factorization":
        return recommend_svd(models["svd"], user_ratings, n=n, user_id=user_id)
    if model_choice == "Genre Content-Based":
        return recommend_content(models["content"], user_ratings, n=n)
    return recommend_popularity(models["popularity"], user_ratings, n=n)


def main() -> None:
    data = load_artifacts()
    imdb_map = load_imdb_map()

    movies = data["movies"]
    ratings = data["ratings"]
    models = data["models"]
    cluster_model = data["cluster_model"]
    comparison_df = data["comparison_df"]
    cold_start_df = data["cold_start_df"]
    clean_rep = data["cleaning_report"]

    popular_movies = movies.sort_values("rating_count", ascending=False)
    title_to_id = dict(zip(popular_movies["title"], popular_movies["movieId"]))
    id_to_title = dict(zip(popular_movies["movieId"], popular_movies["title"]))
    id_to_year = dict(zip(popular_movies["movieId"], popular_movies["release_year_filled"]))
    movie_titles = popular_movies["title"].tolist()

    default_taste = {
        "Matrix, The (1999)": 5.0,
        "Inception (2010)": 5.0,
        "Dark Knight, The (2008)": 5.0,
        "Star Wars: Episode IV - A New Hope (1977)": 4.5,
    }
    if "user_taste_map" not in st.session_state:
        st.session_state["user_taste_map"] = {t: r for t, r in default_taste.items() if t in title_to_id}
    if "similar_focus_mid" not in st.session_state:
        st.session_state["similar_focus_mid"] = None

    # ---- NETFLIX SIDEBAR ----
    st.sidebar.markdown("<div style='font-size:1.55rem;font-weight:900;color:#E50914;letter-spacing:0.08em;'>NETMINE</div>", unsafe_allow_html=True)
    st.sidebar.markdown("---")

    model_choice = st.sidebar.selectbox(
        "Recommendation Engine",
        [
            "Hybrid (Item-CF + SVD + Content)",
            "Item-Based CF",
            "User-Based CF",
            "SVD Matrix Factorization",
            "Genre Content-Based",
            "Popularity Baseline",
        ],
        index=0,
    )
    top_n = st.sidebar.slider("Movies per Shelf", min_value=5, max_value=15, value=10, step=5)
    all_genres = sorted(cluster_model["genres"])
    genre_filter = st.sidebar.multiselect("Filter by Genre", options=all_genres, default=[])
    year_range = st.sidebar.slider("Release Year", min_value=1930, max_value=2018, value=(1950, 2018))
    show_posters = st.sidebar.toggle("Live Movie Posters", value=True)

    st.sidebar.markdown("---")
    s1, s2 = st.sidebar.columns(2)
    s1.metric("Ratings", f"{clean_rep['clean_ratings']:,}")
    s2.metric("Sparsity", f"{clean_rep['sparsity_pct']}%")
    s3, s4 = st.sidebar.columns(2)
    s3.metric("Users", f"{clean_rep['unique_users']}")
    s4.metric("Movies", f"{clean_rep['clean_movies']:,}")

    # ---- NETFLIX TOP NAVBAR ----
    st.markdown(
        """
        <div class="nf-navbar">
            <div>
                <span class="nf-logo">NETMINE</span>
                <span class="nf-tagline">&nbsp;&nbsp;|&nbsp;&nbsp;MOVIE RECOMMENDATION &amp; AUDIENCE MINING</span>
            </div>
            <div class="nf-tagline">MovieLens 100K • Real Trained Models</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_home, tab_cluster, tab_eval, tab_eda = st.tabs([
        "▶ Home & Recommendations",
        "👥 Audience Personas",
        "📊 Model Lab & Cold-Start",
        "🔍 EDA & Insights",
    ])

    # =========================================================================
    # TAB 1: NETFLIX HOME & INTERACTIVE POSTER ROWS
    # =========================================================================
    with tab_home:
        input_mode = st.radio(
            "Profile Mode:",
            ["⭐ My List & Ratings", "👤 Switch MovieLens Profile", "📁 Upload CSV", "🔎 Search Similar"],
            horizontal=True,
            label_visibility="collapsed",
        )

        user_ratings: Dict[int, float] = {}
        selected_user_id: int | None = None

        if input_mode == "⭐ My List & Ratings":
            presets = {
                "Sci-Fi & Action": {
                    "Matrix, The (1999)": 5.0,
                    "Inception (2010)": 5.0,
                    "Dark Knight, The (2008)": 5.0,
                    "Star Wars: Episode IV - A New Hope (1977)": 4.5,
                },
                "Classic Drama": {
                    "Shawshank Redemption, The (1994)": 5.0,
                    "Godfather, The (1972)": 5.0,
                    "Schindler's List (1993)": 4.5,
                    "Forrest Gump (1994)": 4.5,
                },
                "Animation & Family": {
                    "Toy Story (1995)": 5.0,
                    "Finding Nemo (2003)": 5.0,
                    "Lion King, The (1994)": 4.5,
                    "Shrek (2001)": 4.5,
                },
                "Cold-Start (1 Film)": {"Pulp Fiction (1994)": 5.0},
                "Clear My List": {},
            }
            pcols = st.columns(len(presets))
            for col_b, (pname, pmap) in zip(pcols, presets.items()):
                if col_b.button(pname, width="stretch"):
                    st.session_state["user_taste_map"] = {t: r for t, r in pmap.items() if t in title_to_id}
                    st.session_state["similar_focus_mid"] = None
                    st.rerun()

            with st.expander("➕ Rate or Edit Movies in Your List", expanded=False):
                c_add1, c_add2, c_add3 = st.columns([2.5, 1.2, 0.8])
                with c_add1:
                    add_title = st.selectbox("Search catalog (9,742 movies):", options=movie_titles, index=0)
                with c_add2:
                    add_rating = st.slider("Your Rating (★)", 0.5, 5.0, 4.5, 0.5)
                with c_add3:
                    st.write("")
                    st.write("")
                    if st.button("＋ Add to My List", width="stretch", type="primary"):
                        st.session_state["user_taste_map"][add_title] = float(add_rating)
                        st.rerun()

                current_map = st.session_state["user_taste_map"]
                if current_map:
                    rated_tuples = tuple(
                        (int(title_to_id[t]), t, imdb_map.get(int(title_to_id[t])))
                        for t in current_map if t in title_to_id
                    )
                    rated_posters = get_cached_posters(rated_tuples) if show_posters else {}
                    rcols = st.columns(min(len(current_map), 5))
                    to_remove = None
                    for idx, (t, r_val) in enumerate(list(current_map.items())):
                        mid = int(title_to_id[t])
                        with rcols[idx % len(rcols)]:
                            if rated_posters.get(mid):
                                st.image(rated_posters[mid], width="stretch")
                            st.caption(f"**{t}**")
                            new_val = st.slider("★", 0.5, 5.0, float(r_val), 0.5, key=f"s_{mid}", label_visibility="collapsed")
                            st.session_state["user_taste_map"][t] = float(new_val)
                            if st.button("Remove", key=f"rm_{mid}", width="stretch"):
                                to_remove = t
                    if to_remove:
                        del st.session_state["user_taste_map"][to_remove]
                        st.rerun()

            user_ratings = {
                int(title_to_id[t]): float(r)
                for t, r in st.session_state["user_taste_map"].items()
                if t in title_to_id
            }

        elif input_mode == "👤 Switch MovieLens Profile":
            user_ids = sorted(ratings["userId"].unique().tolist())
            u1, u2 = st.columns([1, 2.2])
            selected_user_id = u1.selectbox("MovieLens Profile ID:", options=user_ids, index=0)
            user_ratings = get_user_ratings_dict(ratings, selected_user_id)
            u_hist = (
                ratings[ratings["userId"] == selected_user_id]
                .merge(movies[["movieId", "title", "genres"]], on="movieId", how="left")
                .sort_values(["rating", "timestamp"], ascending=[False, False])
            )
            u2.info(f"Profile **#{selected_user_id}** • {len(u_hist)} watched • Avg {u_hist['rating'].mean():.2f}★ • Top favorite: *{u_hist.iloc[0]['title']}*")

        elif input_mode == "📁 Upload CSV":
            u1, u2 = st.columns([2, 1])
            uploaded = u1.file_uploader("Upload `title,rating` or `movieId,rating` CSV", type=["csv"])
            sample_csv = "title,rating\nMatrix, The (1999),5.0\nInception (2010),4.5\nInterstellar (2014),5.0\n"
            u2.download_button("Download Sample CSV", data=sample_csv, file_name="sample_ratings.csv", mime="text/csv")
            if uploaded is not None:
                try:
                    up_df = pd.read_csv(uploaded)
                    if "rating" in up_df.columns and "movieId" in up_df.columns:
                        for r in up_df.itertuples(index=False):
                            mid, val = int(r.movieId), float(r.rating)
                            if mid in id_to_title and 0.5 <= val <= 5.0:
                                user_ratings[mid] = val
                    elif "rating" in up_df.columns and "title" in up_df.columns:
                        lower_map = {t.lower(): mid for t, mid in title_to_id.items()}
                        for r in up_df.itertuples(index=False):
                            t_key, val = str(r.title).strip().lower(), float(r.rating)
                            if t_key in lower_map and 0.5 <= val <= 5.0:
                                user_ratings[int(lower_map[t_key])] = val
                    if user_ratings:
                        st.success(f"Loaded {len(user_ratings)} movie ratings!")
                except Exception as exc:
                    st.error(f"CSV error: {exc}")

        else:  # Search Similar
            seed_title = st.selectbox("Choose a movie to explore similar titles:", options=movie_titles, index=0)
            seed_id = int(title_to_id[seed_title])
            sim_df = get_similar_movies(models["content"], seed_id, n=top_n)
            st.markdown(f"<div class='nf-row-heading'>More Like {html.escape(seed_title)}</div>", unsafe_allow_html=True)
            if not sim_df.empty:
                sim_tuples = tuple((int(r.movieId), r.title, imdb_map.get(int(r.movieId))) for r in sim_df.itertuples(index=False))
                sim_posters = get_cached_posters(sim_tuples) if show_posters else {}
                cols = st.columns(5)
                for i, r in enumerate(sim_df.itertuples(index=False)):
                    with cols[i % 5]:
                        st.markdown(
                            render_netflix_card(i + 1, r.title, r.genres, float(r.score), r.explanation, sim_posters.get(int(r.movieId)), is_similarity=True),
                            unsafe_allow_html=True,
                        )

        # ---- NETFLIX HERO SPOTLIGHT + MULTI-ROW POSTER SHELVES ----
        if input_mode != "🔎 Search Similar":
            pool_n = max(top_n * 5, 50)
            recs = run_selected_model(model_choice, models, user_ratings, n=pool_n, user_id=selected_user_id)
            if not recs.empty:
                recs["year"] = recs["movieId"].map(id_to_year).fillna(2000).astype(int)
                recs = recs[(recs["year"] >= year_range[0]) & (recs["year"] <= year_range[1])]
                recs = filter_by_genres(recs, genre_filter)
                recs = recs.head(top_n).reset_index(drop=True)

            # Audience Persona Strip
            persona_info = predict_user_cluster(cluster_model, user_ratings, movies)
            top_g_str = ", ".join(persona_info["top_genres"]) if persona_info["top_genres"] else "Popular Favorites"
            st.markdown(
                f"""
                <div class="nf-persona-strip">
                    <span style="color:#E50914;font-weight:800;font-size:0.78rem;letter-spacing:0.08em;">AUDIENCE PERSONA</span>
                    &nbsp;&nbsp;<b style="font-size:1.05rem;">{html.escape(persona_info['persona'])}</b>
                    &nbsp;&nbsp;<span style="color:#b3b3b3;font-size:0.86rem;">({html.escape(top_g_str)}) — {html.escape(persona_info['description'])}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if recs.empty:
                st.warning("No titles match your filters. Try clearing the genre filter or expanding the year range.")
            else:
                # Batch-fetch posters for main shelf
                rec_tuples = tuple((int(r.movieId), r.title, imdb_map.get(int(r.movieId))) for r in recs.itertuples(index=False))
                posters = get_cached_posters(rec_tuples) if show_posters else {}

                # ---- FEATURED #1 NETFLIX HERO SPOTLIGHT ----
                hero = recs.iloc[0]
                hero_mid = int(hero["movieId"])
                hero_poster = posters.get(hero_mid)
                hero_match = score_to_match_pct(float(hero["score"]))
                hero_img = (
                    f"<img src='{html.escape(hero_poster)}' alt='{html.escape(hero['title'])}'/>"
                    if hero_poster
                    else "<div class='nf-poster-fallback'><div style='font-size:2.6rem;color:#E50914;'>▶</div></div>"
                )
                hero_pills = "".join(
                    f"<span class='nf-genre'>{html.escape(g)}</span>"
                    for g in str(hero["genres"]).split("|")[:4] if g
                )
                st.markdown(
                    f"""
                    <div class="nf-hero">
                        <div class="nf-hero-poster">{hero_img}</div>
                        <div>
                            <div class="nf-badge-top">#1 Top Pick For You • {html.escape(model_choice)}</div>
                            <div class="nf-hero-title">{html.escape(hero['title'])}</div>
                            <div>
                                <span class="nf-match">{hero_match}% Match</span>
                                <span style="color:#b3b3b3;font-size:0.88rem;margin-right:10px;">Est. {hero['score']:.2f}★</span>
                                {hero_pills}
                            </div>
                            <div class="nf-hero-reason">{html.escape(hero['explanation'])}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # ---- ROW 1: TOP PICKS FOR YOU ----
                st.markdown(f"<div class='nf-row-heading'>Top Picks For You ({html.escape(model_choice)})</div>", unsafe_allow_html=True)
                cols = st.columns(5)
                for idx, r in enumerate(recs.itertuples(index=False)):
                    mid = int(r.movieId)
                    with cols[idx % 5]:
                        st.markdown(
                            render_netflix_card(idx + 1, r.title, r.genres, float(r.score), r.explanation, posters.get(mid)),
                            unsafe_allow_html=True,
                        )
                        b1, b2 = st.columns(2)
                        if input_mode == "⭐ My List & Ratings":
                            if b1.button("👍 5★", key=f"like_{mid}_{idx}", width="stretch"):
                                st.session_state["user_taste_map"][r.title] = 5.0
                                st.rerun()
                        if b2.button("More Like", key=f"sim_{mid}_{idx}", width="stretch"):
                            st.session_state["similar_focus_mid"] = mid

                # Interactive "More Like This" Shelf on click
                if st.session_state.get("similar_focus_mid"):
                    f_mid = st.session_state["similar_focus_mid"]
                    f_title = id_to_title.get(f_mid, f"Movie {f_mid}")
                    sc1, sc2 = st.columns([5, 1])
                    sc1.markdown(f"<div class='nf-row-heading'>Because You Selected {html.escape(f_title)}</div>", unsafe_allow_html=True)
                    if sc2.button("✕ Close", key="close_sim"):
                        st.session_state["similar_focus_mid"] = None
                        st.rerun()
                    sim_sub = get_similar_movies(models["content"], f_mid, n=5)
                    if not sim_sub.empty:
                        st_tuples = tuple((int(r.movieId), r.title, imdb_map.get(int(r.movieId))) for r in sim_sub.itertuples(index=False))
                        st_posters = get_cached_posters(st_tuples) if show_posters else {}
                        s_cols = st.columns(5)
                        for i, r in enumerate(sim_sub.itertuples(index=False)):
                            with s_cols[i % 5]:
                                st.markdown(
                                    render_netflix_card(i + 1, r.title, r.genres, float(r.score), r.explanation, st_posters.get(int(r.movieId)), is_similarity=True),
                                    unsafe_allow_html=True,
                                )

                # ---- ROW 2: TRENDING NOW (POPULARITY SHELF) ----
                st.markdown("<div class='nf-row-heading'>Trending Now on MovieLens</div>", unsafe_allow_html=True)
                trend_df = recommend_popularity(models["popularity"], user_ratings, n=5)
                tr_tuples = tuple((int(r.movieId), r.title, imdb_map.get(int(r.movieId))) for r in trend_df.itertuples(index=False))
                tr_posters = get_cached_posters(tr_tuples) if show_posters else {}
                tcols = st.columns(5)
                for i, r in enumerate(trend_df.itertuples(index=False)):
                    with tcols[i % 5]:
                        st.markdown(
                            render_netflix_card(i + 1, r.title, r.genres, float(r.score), r.explanation, tr_posters.get(int(r.movieId))),
                            unsafe_allow_html=True,
                        )

                # ---- ROW 3: BECAUSE YOU LIKED <TOP RATED MOVIE> ----
                if user_ratings:
                    fav_mid = get_top_rated_movie_id(user_ratings)
                    fav_title = id_to_title.get(fav_mid, "Your Favorite")
                    because_df = get_similar_movies(models["content"], fav_mid, n=5)
                    if not because_df.empty:
                        st.markdown(f"<div class='nf-row-heading'>Because You Watched {html.escape(fav_title)}</div>", unsafe_allow_html=True)
                        bc_tuples = tuple((int(r.movieId), r.title, imdb_map.get(int(r.movieId))) for r in because_df.itertuples(index=False))
                        bc_posters = get_cached_posters(bc_tuples) if show_posters else {}
                        bcols = st.columns(5)
                        for i, r in enumerate(because_df.itertuples(index=False)):
                            with bcols[i % 5]:
                                st.markdown(
                                    render_netflix_card(i + 1, r.title, r.genres, float(r.score), r.explanation, bc_posters.get(int(r.movieId)), is_similarity=True),
                                    unsafe_allow_html=True,
                                )

    # =========================================================================
    # TAB 2: AUDIENCE CLUSTERS
    # =========================================================================
    with tab_cluster:
        st.subheader("Audience Mining — User Preference Personas (K-Means + PCA)")
        st.dataframe(cluster_model["summary_df"], width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            users_df = cluster_model["clustered_users"]
            fig_scatter = px.scatter(
                users_df, x="pc1", y="pc2", color="persona", size="rating_count",
                hover_data=["userId", "rating_mean", "rating_count"],
                template="plotly_dark", title="2D PCA Projection of Audience Segments",
            )
            if user_ratings:
                p_info = predict_user_cluster(cluster_model, user_ratings, movies)
                fig_scatter.add_trace(go.Scatter(
                    x=[p_info["pc1"]], y=[p_info["pc2"]], mode="markers+text",
                    text=["YOU"], textposition="top center",
                    marker=dict(size=18, color="#E50914", symbol="star", line=dict(color="white", width=1.5)),
                    name="You",
                ))
            st.plotly_chart(fig_scatter, width="stretch")

        with c2:
            genres = cluster_model["genres"]
            c_means = cluster_model["cluster_means"][genres]
            top_g = c_means.mean().sort_values(ascending=False).head(12).index.tolist()
            heat_df = c_means[top_g].copy()
            heat_df.index = [cluster_model["personas"][int(c)]["name"] for c in heat_df.index]
            fig_heat = px.imshow(heat_df, text_auto=".2f", aspect="auto", color_continuous_scale="Reds", template="plotly_dark", title="Genre Affinity by Audience Persona")
            st.plotly_chart(fig_heat, width="stretch")

    # =========================================================================
    # TAB 3: MODEL EVALUATION & COLD-START
    # =========================================================================
    with tab_eval:
        st.subheader("Held-Out Model Evaluation (80/20 Per-User Chronological Split)")
        st.dataframe(comparison_df, width="stretch", hide_index=True)

        e1, e2 = st.columns(2)
        with e1:
            fig_err = px.bar(comparison_df, x="Model", y=["RMSE", "MAE"], barmode="group", template="plotly_dark", color_discrete_sequence=["#E50914", "#46d369"], title="Rating Error (Lower is Better)")
            fig_err.update_layout(xaxis_tickangle=-25)
            st.plotly_chart(fig_err, width="stretch")
        with e2:
            fig_div = px.scatter(comparison_df, x="Diversity_ILD", y="Precision@10", size="Coverage_pct", color="Model", text="Model", template="plotly_dark", title="Accuracy vs. Diversity (Size = Catalog Coverage %)")
            fig_div.update_traces(textposition="top center")
            st.plotly_chart(fig_div, width="stretch")

        st.markdown("#### Cold-Start & Long-Tail Error Analysis")
        rmse_cols = [c for c in cold_start_df.columns if c.endswith("_RMSE")]
        st.plotly_chart(px.line(cold_start_df, x="item_bucket", y=rmse_cols, markers=True, template="plotly_dark", title="RMSE by Training Item Popularity"), width="stretch")

    # =========================================================================
    # TAB 4: EDA & INSIGHTS
    # =========================================================================
    with tab_eda:
        st.subheader("Exploratory Data Analysis & Key Insights")
        g1, g2 = st.columns(2)
        with g1:
            r_dist = ratings["rating"].value_counts().sort_index().reset_index()
            r_dist.columns = ["Rating", "Count"]
            st.plotly_chart(px.bar(r_dist, x="Rating", y="Count", template="plotly_dark", color_discrete_sequence=["#E50914"], title="Rating Distribution"), width="stretch")
        with g2:
            genre_exploded = movies["genre_list"].explode().value_counts().head(12).reset_index()
            genre_exploded.columns = ["Genre", "Movies"]
            st.plotly_chart(px.bar(genre_exploded.sort_values("Movies"), x="Movies", y="Genre", orientation="h", template="plotly_dark", color_discrete_sequence=["#E50914"], title="Top 12 Genres"), width="stretch")


if __name__ == "__main__":
    main()
