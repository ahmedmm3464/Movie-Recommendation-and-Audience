# Movie Recommendation & Audience Mining

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Streamlit](https://img.shields.io/badge/App-Streamlit-ff4b4b)
![Dataset](https://img.shields.io/badge/Dataset-MovieLens%20ml--latest--small-green)
![Course](https://img.shields.io/badge/Course-AIE323%20Data%20Mining-orange)

A complete, end-to-end Data Mining application built on **MovieLens (`ml-latest-small`)**. It combines Exploratory Data Analysis, Collaborative Filtering, Matrix Factorization, Content-Based Recommendation, Audience Clustering, and an interactive **Streamlit** web application.

## 📑 Table of Contents

- [Repository Structure](#-repository-structure)
- [Key Results](#-key-results)
- [Quickstart](#-quickstart-run-locally)
- [Deploying Publicly](#-deploying-publicly-free-on-streamlit-community-cloud)
- [Code Design](#-code-design)

## 📁 Repository Structure

```text
movie-recommendation-mining/
├── app.py                                      # Interactive Streamlit web application
├── requirements.txt                            # Python dependencies
├── data/
│   └── ml-latest-small/                        # MovieLens dataset (movies, ratings, tags, links)
├── src/
│   ├── data_prep.py                            # Data loading, cleaning, feature engineering, chronological split
│   ├── models.py                               # Simple functional models: Popularity, Content, User-CF, Item-CF, SVD, Hybrid
│   ├── clustering.py                           # Audience Mining: PCA + K-Means & Hierarchical user segmentation
│   ├── evaluation.py                           # RMSE, MAE, Precision@K, Recall@K, NDCG@K, Coverage, Diversity, Novelty, Cold-Start
│   ├── train_pipeline.py                       # End-to-end training, tuning, evaluation & model export script
│   ├── build_notebook.py                       # Notebook generator script
│   └── build_report.py                         # Concise PDF report generator
├── models/
│   └── artifacts.joblib                        # Saved trained models & evaluation results (~9.2 MB)
├── notebooks/
│   └── movie_recommendation_pipeline.ipynb     # Full executed Jupyter Notebook (12 EDA visuals + modeling + analysis)
└── reports/
    ├── Project5_Movie_Recommendation_Report.pdf
    ├── model_comparison.csv
    ├── cold_start_analysis.csv
    ├── audience_clusters.csv
    └── figures/                                # Saved high-resolution charts
```

## 📊 Key Results

Evaluated with a **leakage-safe 80/20 per-user chronological split**.

| Model | RMSE ↓ | MAE ↓ | Precision@10 ↑ | NDCG@10 ↑ | Coverage % | Diversity (ILD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Popularity Baseline | 1.0060 | 0.7785 | 0.0467 | 0.0686 | 0.4% | 0.654 |
| Genre Content-Based | 0.9293 | 0.7234 | 0.0040 | 0.0039 | **7.3%** | 0.132 |
| User-Based CF (`k=20`) | 0.9256 | 0.7037 | 0.0067 | 0.0091 | 5.8% | 0.708 |
| Item-Based CF (`k=50`) | 0.9060 | 0.6886 | 0.0360 | 0.0408 | 2.8% | 0.689 |
| SVD Matrix Factorization (`f=20`) | 0.9072 | 0.6954 | 0.0433 | 0.0560 | 1.1% | **0.730** |
| **Hybrid (Item-CF + SVD + Content)** | **0.8708** | **0.6665** | **0.0480** | 0.0573 | 1.7% | 0.698 |

## 🚀 Quickstart (Run Locally)

1. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Retrain models and regenerate evaluation artifacts**

   ```bash
   python -m src.train_pipeline
   ```

3. **Launch the interactive Streamlit web app**

   ```bash
   streamlit run app.py
   ```

4. **Open the Jupyter Notebook**

   ```bash
   jupyter notebook notebooks/movie_recommendation_pipeline.ipynb
   ```

## ☁️ Deploying Publicly (Free on Streamlit Community Cloud)

1. Push this folder to a public **GitHub repository**. `models/artifacts.joblib` is only ~9.2 MB, so it commits cleanly without Git LFS.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, then select your repository, branch (`main`), and main file path: `app.py`.
4. Click **Deploy**. Your public URL will be live in about 2 minutes.

## 🧩 Code Design

All core logic in `src/` uses **plain, readable Python functions** (no complex class hierarchies), so every team member can explain it:

- Every model has three simple functions: `fit_*`, `predict_*`, and `recommend_*`.
- `app.py` loads the real trained models from `models/artifacts.joblib` and runs live inference, explanations, and cluster assignment.
