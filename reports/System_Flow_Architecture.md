# System Architecture & Data Flow — NETMINE (Project 5)

This document explains how every part of **Movie Recommendation & Audience Mining (AIE323)** connects together — from raw MovieLens CSV files to offline training, FastAPI REST endpoints, and the Netflix-style web frontend.

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    subgraph DATA["1. Raw Dataset (data/ml-latest-small)"]
        M["movies.csv (9,742)"]
        R["ratings.csv (100,836)"]
        T["tags.csv (3,683)"]
        L["links.csv (IMDb IDs)"]
    end

    subgraph OFFLINE["2. Offline Data Mining Pipeline (src/)"]
        DP["data_prep.py\nClean, Features, 80/20 Split"]
        MD["models.py\nPopularity, Content, User-CF,\nItem-CF, SVD, Hybrid"]
        CL["clustering.py\nStandardScaler + PCA(8)\n+ K-Means (K=5)"]
        EV["evaluation.py\nRMSE, MAE, P@10, NDCG,\nDiversity, Cold-Start"]
    end

    ART[("models/artifacts.joblib\n(9.2 MB Trained Models\n& Evaluation Tables)")]

    subgraph BACKEND["3. Backend API (backend/main.py)"]
        API["FastAPI REST Server\n/api/recommend\n/api/similar/{id}\n/api/clusters\n/api/evaluation"]
        PST["src/posters.py\nParallel IMDb Poster\nFetcher + Cache"]
    end

    subgraph FRONTEND["4. Frontend UI (frontend/)"]
        UI["Netflix Dark Web UI\nindex.html + styles.css + app.js\nPoster Rows & Plotly Charts"]
    end

    M & R & T --> DP
    DP --> MD & CL & EV
    MD & CL & EV --> ART
    ART --> API
    L --> PST
    PST <--> API
    API <-->|"JSON over HTTP (fetch)"| UI
```

---

## 2. Offline Pipeline Flow (Training & Evaluation)

When you run `python -m src.train_pipeline`, the system executes these 6 leakage-safe stages:

```mermaid
flowchart TD
    S1["Step 1: Load & Clean\nDrop invalid ratings, deduplicate (keep latest),\nextract release_year & decade, build content_soup"]
    S2["Step 2: Leakage-Safe 80/20 Split\nSort each user by timestamp:\nEarliest 80% -> Train (80,672) | Latest 20% -> Test (20,164)"]
    S3["Step 3: Hyperparameter Tuning\nTune User-CF (k=20), Item-CF (k=50), SVD (f=20)"]
    S4["Step 4: Multi-Metric Evaluation\nCompute RMSE, MAE, Precision@10, NDCG@10,\nCatalog Coverage, Diversity (ILD), Novelty & Cold-Start RMSE"]
    S5["Step 5: Audience Mining (Clustering)\n23 User Features -> StandardScaler -> PCA(8) -> K-Means (K=5)\nGenerate 5 Interpretable Audience Personas"]
    S6["Step 6: Retrain & Export\nRetrain final production models on 100% clean data\nSave compact models/artifacts.joblib (9.2 MB) + CSV reports"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6
```

---

## 3. Live Online Flow (Frontend ↔ Backend Request Cycle)

When a user opens `http://127.0.0.1:8000` and rates movies or switches algorithms:

```mermaid
sequenceDiagram
    actor User as User (Browser)
    participant FE as Frontend (app.js)
    participant BE as FastAPI Backend (backend/main.py)
    participant ML as Trained Models (artifacts.joblib)
    participant IMDb as IMDb Poster Service

    User->>FE: Selects movies / star ratings / algorithm
    FE->>BE: POST /api/recommend (ratings, model, genre, year)
    BE->>ML: Run selected model (Hybrid / Item-CF / User-CF / SVD / Content)
    ML-->>BE: Top-N movies + scores + explanations
    BE->>ML: predict_user_cluster(user_ratings)
    ML-->>BE: Live Audience Persona (e.g., Action & Adventure Fans)
    BE->>IMDb: Fetch missing posters in parallel (cached in memory)
    IMDb-->>BE: HD Poster URLs
    BE-->>FE: JSON { hero, recommendations, trending, because_you_watched, persona }
    FE-->>User: Renders Netflix #1 Hero Spotlight + Poster Shelves + Persona Banner
```

---

## 4. How the Adaptive Hybrid Model Decides

| User History Size | Item-CF Weight | SVD Weight | Genre Content Weight | Why |
| :--- | :---: | :---: | :---: | :--- |
| **0 Ratings (Cold-Start)** | 0% | 0% | Fallback → **Popularity** | No personal history yet; shows Bayesian top-rated favorites |
| **1–4 Ratings (Warm-Up)** | 25% | 25% | **50%** | Few co-ratings exist; Genre/Tag TF-IDF prevents noisy CF picks |
| **5+ Ratings (Active User)** | **40%** | **40%** | 20% | Full collaborative + latent factor power with metadata stability |

---

## 5. Folder Responsibility Map (Easy for Team Presentation)

| Folder / File | Layer | Responsibility |
| :--- | :--- | :--- |
| `data/ml-latest-small/` | Data | Raw MovieLens CSV tables (`movies`, `ratings`, `tags`, `links`) |
| `src/` | Data Mining Core | Pure functions for cleaning, modeling, clustering, evaluation, and training |
| `models/artifacts.joblib` | Model Store | Serialized real trained models & evaluation metrics (9.2 MB) |
| `backend/main.py` | Backend API | FastAPI REST server exposing `/api/*` endpoints & Swagger `/docs` |
| `frontend/` | Frontend UI | Separated Netflix-style `index.html`, `styles.css`, and `app.js` |
| `app.py` | Alt. Deployment | Standalone Streamlit version (optional 1-click Streamlit Cloud deploy) |
| `notebooks/` & `reports/` | Deliverables | Executed Jupyter Notebook, IEEE PDF/LaTeX Report, and Functions Guide PDF |
