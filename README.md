# CSE6242
CSE6242 DVA Final Project: Analysis of Skills in an Evolving Occupational Landscape

## Architecture
- `scripts/build_assets.py`: Offline NLP/clustering pipeline (TF-IDF -> PCA -> K-Means) that processes raw job postings and exports pre-computed assets (`dashboard_data.parquet`, `skills_table.csv`, `tfidf_model.joblib`, and `pca_model.joblib`) to `data/` and `models/`.
- `app.py`: Interactive Streamlit dashboard that benchmarks a user's skills against semantic skill clusters, estimates salary lift for missing skills, visualizes 2D PCA skill neighborhoods, and tracks compensation bands and weekly hiring velocity.

## Data & Performance Notes
- **Local vs. Cloud Row Limits:** Full datasets (e.g., 309,267 rows in `data/dashboard_data.parquet`) can be used locally where more memory is available, whereas hosted Streamlit Community Cloud (`streamlit.app`) deployments cap row counts (e.g. 100k rows) to stay within container memory limits during reruns and text vectorization.
- **Memory & Speed Optimizations:** `app.py` uses Arrow-backed string columns (`string[pyarrow]`) and categorical dtypes, avoids unnecessary DataFrame copies during filtering, samples large text/scatter subsets when needed, and caches expensive computations (`@st.cache_resource` and `@st.cache_data`).

## Running the Dashboard (No Raw Data Needed)
The pre-computed embeddings, models, and dashboard dataset are already included in `data/` and `models/`.
1. `pip install -r requirements.txt`
2. `streamlit run app.py`

(Optional) Local runs use the full dataset, whereas hosted streamlit.app browser deployments are capped at 60,000 rows. If using an environment-based check (such as STREAMLIT_RUNTIME_ENV=local or /mount/src detection), set your local environment variable before launching streamlit run app.py and clear Streamlit cache (C or Clear cache) after changing row limits.

## Re-running the Modeling Pipeline
The raw dataset files (`jobs_cleaned.csv`, `jobs_skills_cleaned.parquet`, and `jobs_skills_cleaned2.parquet`) are excluded from GitHub due to file size limits.
1. Download `jobs_cleaned.csv`, `jobs_skills_cleaned.parquet`, and `jobs_skills_cleaned2.parquet` from Project Team Shared Drive.
2. Place them in `raw_data/` (`raw_data/jobs_cleaned.csv`, `raw_data/jobs_skills_cleaned.parquet`, and `raw_data/jobs_skills_cleaned2.parquet` — this folder is gitignored).
3. Run `python scripts/build_assets.py` to regenerate `data/` and `models/`.

## Tooling & AI Disclosure
All analytical design, feature engineering, clustering methodology, and dashboard architecture were designed by the team. Generative AI was used to assist with code refactoring, memory/performance optimization, Streamlit/Plotly UI boilerplate, and repository organization for cloud deployment.