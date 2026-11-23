# CSE6242
CSE6242 DVA Final Project

## Architecture
- `scripts/build_assets.py`: Offline NLP/clustering pipeline (TF-IDF -> PCA -> K-Means) that processes the raw job postings and exports lightweight assets to `data/` and `models/`.
- `app.py`: Interactive Streamlit dashboard that loads the pre-computed assets for fast cloud deployment.

## Running the Dashboard (No Raw Data Needed)
The pre-computed embeddings and models are already included in `data/` and `models/`.
1. `pip install -r requirements.txt`
2. `streamlit run app.py`

## Re-running the Modeling Pipeline (Optional)
The raw dataset (`jobs_cleaned.csv`) is excluded from GitHub due to file size limits.
1. Download `jobs_cleaned.csv` from Project Team Shared Drive.
2. Place it in `raw_data/jobs_cleaned.csv` (this folder is gitignored).
3. Run `python scripts/build_assets.py` to regenerate `data/` and `models/`.

## Tooling & AI Disclosure: 
All analytical design, feature engineering, clustering methodology, and dashboard architecture were designed by the team. Generative AI was used to assist with code refactoring, Streamlit/Plotly UI boilerplate, and repository organization for cloud deployment.