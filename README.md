# CSE6242
CSE6242 DVA Final Project: Analysis of Skills in an Evolving Occupational Landscape

## Architecture
- `scripts/build_assets.py`: Offline NLP/clustering pipeline (TF-IDF -> PCA -> K-Means) that processes raw job postings and exports pre-computed assets (`dashboard_data.parquet`, `skills_table.csv`, `tfidf_model.joblib`, and `pca_model.joblib`) to `data/` and `models/`.
- `app.py`: Interactive Streamlit dashboard (`networkx` + Plotly) featuring an interactive skill domain co-occurrence network at the top, followed by skill benchmarking against semantic clusters, missing-skill salary lift analysis, 2D PCA skill neighborhoods, compensation bands, and weekly hiring velocity.

## Data & Repository Assets
- **Dashboard & Clustering Assets (`data/` & `models/`):**
  - `data/dashboard_data.parquet`: Job postings dataset with cluster assignments and 2D PCA coordinates.
  - `data/skills_table.csv`: Summary of top defining terms per K-Means cluster.
  - `models/tfidf_model.joblib` & `models/pca_model.joblib`: Fitted TF-IDF vectorizer and PCA transformer for projecting user skills.
- **Skill Co-Occurrence Network Assets (`data/`):**
  - `data/skills.csv`: 110 tracked skills grouped into 5 macro skill domains, including posting counts, salary metrics, and top job titles.
  - `data/skill_edges.csv`: Pairwise skill co-occurrence pairs (`both` shared postings and `lift` relative to independence).
- **Local vs. Cloud Row Limits:** Full datasets (e.g., 309,267 rows in `data/dashboard_data.parquet`) can be used locally where more memory is available, whereas hosted Streamlit Community Cloud (`streamlit.app`, detected via `/mount/src`) caps `dashboard_data.parquet` at 60,000 rows (`random_state=76`) to stay within container memory limits during reruns and text vectorization.
- **Memory & Speed Optimizations:** `app.py` uses Arrow-backed string columns (`string[pyarrow]`) and categorical dtypes, avoids unnecessary DataFrame copies during filtering, samples large text/scatter subsets when needed, and caches expensive computations (`@st.cache_resource` and `@st.cache_data`).

## Running the Dashboard (No Raw Data Needed)
All pre-computed assets required to run the dashboard—including `data/skills.csv`, `data/skill_edges.csv`, `data/dashboard_data.parquet`, `data/skills_table.csv`, and `models/*.joblib`—are already included in the repository.
1. `pip install -r requirements.txt`
2. `streamlit run app.py`

Local runs use the full dataset, whereas hosted `streamlit.app` browser deployments are capped at 30,000 rows for the posting-level benchmark dataset. If using an environment-based check (such as `STREAMLIT_RUNTIME_ENV=local` or `/mount/src` detection), set your local environment variable before launching `streamlit run app.py` and clear Streamlit cache (`C` or **Clear cache**) after changing row limits.

## Re-running the Modeling Pipeline
The raw dataset files (`jobs_cleaned.csv`, `jobs_skills_cleaned.parquet`, and `jobs_skills_cleaned2.parquet`) are excluded from GitHub due to file size limits.
1. Download `jobs_cleaned.csv`, `jobs_skills_cleaned.parquet`, and `jobs_skills_cleaned2.parquet` from Project Team Shared Drive.
2. Place them in `raw_data/` (`raw_data/jobs_cleaned.csv`, `raw_data/jobs_skills_cleaned.parquet`, and `raw_data/jobs_skills_cleaned2.parquet` — this folder is gitignored).
3. Run `python scripts/build_assets.py` to regenerate `data/` and `models/` (ensure `data/skills.csv` and `data/skill_edges.csv` remain in `data/` for the network view).

## Run Guide: Data Cleaning and Computational Analysis Pipeline
### Stage 1: Data Cleaning
The instructions below explain how to run our data pipeline on the file data-pipeline/comeet.parquet. Our group ran this data pipeline on a larger set of parquet files.

1. Run the file `get_data.ipynb` in the `data-pipeline` folder. This will create the file `with_salary.parquet` in the `data-pipeline` folder.
2. Run the file `explore_data.ipynb` in the `data-pipeline` folder. This will create the file `job_skills_cleaned.parquet` in the `data-pipeline` folder.
3. Note that this newly created version of `job_skills_cleaned.parquet` is not the full version, as it only has data from one job board rather than the full set of files used by the actual pipeline.

### Stage 2: Computational Analysis
The output(s) from Stage 1 data cleaning are fed into the computational analysis notebook to run through the models. In step 0 of the notebook, set the input data directory (DATA_DIR), the stage 1 output data file names (DATA_PATHS), and the stage 2 output directory (OUT_DIR). The computation notebook is set to run the analysis on either a cpu or Google Colab's T4 GPU. The current uploaded version is set to the CPU, and the saved output visuals/stats are on form CPU. To run the process with T4, comment out the CPU cells in section 3 and uncomment the GPU cells. There are 5 files used for the dashboard stored in the output directory (See above for running dashboard): 
- `postings.parquet`
- `posting_skills.parquet`
- `skills.csv`
- `skill_edges.csv`
- `clusters.csv`

The notebook itself contains more detailed information on each section, with checkpoints, to guide a user run
