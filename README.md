# CSE6242
CSE6242 DVA Final Project: Analysis of Skills in an Evolving Occupational Landscape
## DESCRIPTION
This project investigates occupational skill demand, skill relationships, and associations between skills and advertised compensation using natural language processing, machine learning, and interactive visualization of real-world job postings.

The package includes a Streamlit dashboard, a data cleaning notebook, computational analysis code, and precomputed dashboard assets. The dashboard supports skill co-occurrence exploration, skill benchmarking, missing-skill salary lift analysis, PCA skill neighborhoods, compensation bands, and weekly posting trends.
### Architecture
- `scripts/build_assets.py`: Offline NLP/clustering pipeline (TF-IDF -> PCA -> K-Means) that processes raw job postings and exports pre-computed assets (`dashboard_data.parquet`, `skills_table.csv`, `tfidf_model.joblib`, and `pca_model.joblib`) to `data/` and `models/`.
- `app.py`: Interactive Streamlit dashboard (`networkx` + Plotly) featuring an interactive skill domain co-occurrence network at the top, followed by skill benchmarking against semantic clusters, missing-skill salary lift analysis, 2D PCA skill neighborhoods, compensation bands, and weekly hiring velocity.

### Data & Repository Assets
- **Dashboard & Clustering Assets (`data/` & `models/`):**
  - `data/dashboard_data.parquet`: Job postings dataset with cluster assignments and 2D PCA coordinates.
  - `data/skills_table.csv`: Summary of top defining terms per K-Means cluster.
  - `models/tfidf_model.joblib` & `models/pca_model.joblib`: Fitted TF-IDF vectorizer and PCA transformer for projecting user skills.
- **Skill Co-Occurrence Network Assets (`data/`):**
  - `data/skills.csv`: 110 tracked skills grouped into 5 macro skill domains, including posting counts, salary metrics, and top job titles.
  - `data/skill_edges.csv`: Pairwise skill co-occurrence pairs (`both` shared postings and `lift` relative to independence).
- **Local vs. Cloud Row Limits:** Full datasets (e.g., 309,267 rows in `data/dashboard_data.parquet`) can be used locally where more memory is available, whereas hosted Streamlit Community Cloud (`streamlit.app`, detected via `/mount/src`) caps `dashboard_data.parquet` at 60,000 rows (`random_state=76`) to stay within container memory limits during reruns and text vectorization.
- **Memory & Speed Optimizations:** `app.py` uses Arrow-backed string columns (`string[pyarrow]`) and categorical dtypes, avoids unnecessary DataFrame copies during filtering, samples large text/scatter subsets when needed, and caches expensive computations (`@st.cache_resource` and `@st.cache_data`).
## INSTALLATION
### Run Guide: Data Cleaning and Computational Analysis Pipeline
#### Stage 1: Data Cleaning
The data cleaning and exploratory analysis pipeline is implemented in CODE/explore_data.ipynb. A small demonstration dataset (boards_comeet.parquet) is provided in CODE/data/ to demonstrate the pipeline without requiring access to the full dataset that our group ran this data pipeline on (7 total job boards).

To execute the data cleaning pipeline:

1. Extract team076final.zip, preserving the provided directory structure.
2. Navigate to the CODE/data-pipeline directory and open explore_data.ipynb.
3. Run the initial setup cells to install dependencies and import the necessary packages.
4. Load the provided input dataset, boards_comeet.parquet, located in the CODE/data-pipeline directory.
5. Execute the relevant df cells and shared helper functions in order. Skip df2-specific cells and original Google Cloud Storage, Google Drive, and intermediate dataset loading cells. These are retained to document the original two-dataset analysis. Do not use Run All without disabling these cells.
6.  Export the processed dataset using the notebook’s output step. The processed dataset is exported to CODE/output/jobs_skills_cleaned.parquet, which serves as the input for Stage 2: Computational Analysis.

The notebook contains additional documentation and intermediate outputs to guide users through each processing step.

The included dataset is intended for demonstration purposes. Results will differ from those presented in the final report, which utilized a substantially larger dataset.
The original public dataset is available at:
https://backend.dehnbostele.workers.dev/

#### Stage 2: Computational Analysis
The output(s) from Stage 1 data cleaning are fed into the computational analysis notebook to run through the models. 
1. In step 0 of the notebook, set the input data directory (DATA_DIR), the stage 1 output data file names (DATA_PATHS), and the stage 2 output directory (OUT_DIR).
2. The computation notebook is set to run the analysis on either a cpu or Google Colab's T4 GPU.
3. The current uploaded version is set to the CPU, and the saved output visuals/stats are on form CPU.
4. To run the process with T4, comment out the CPU cells in section 3 and uncomment the GPU cells.
5. There are 5 files used for the dashboard stored in the output directory (See above for running dashboard): 
- `postings.parquet`
- `posting_skills.parquet`
- `skills.csv`
- `skill_edges.csv`
- `clusters.csv`

The notebook itself contains more detailed information on each section, with checkpoints, to guide a user run
## EXECUTION
### Running the Dashboard (No Raw Data Needed)
All pre-computed assets required to run the dashboard—including `data/skills.csv`, `data/skill_edges.csv`, `data/dashboard_data.parquet`, `data/skills_table.csv`, and `models/*.joblib`—are already included in the repository.
1. `pip install -r requirements.txt`
2. `streamlit run app.py`

Local runs use the full dataset, whereas hosted `streamlit.app` browser deployments are capped at 30,000 rows for the posting-level benchmark dataset. If using an environment-based check (such as `STREAMLIT_RUNTIME_ENV=local` or `/mount/src` detection), set your local environment variable before launching `streamlit run app.py` and clear Streamlit cache (`C` or **Clear cache**) after changing row limits.

### Re-running the Modeling Pipeline
The raw dataset files (`jobs_cleaned.csv`, `jobs_skills_cleaned.parquet`, and `jobs_skills_cleaned2.parquet`) are excluded from GitHub due to file size limits.
1. Download `jobs_cleaned.csv`, `jobs_skills_cleaned.parquet`, and `jobs_skills_cleaned2.parquet` from Project Team Shared Drive.
2. Place them in `raw_data/` (`raw_data/jobs_cleaned.csv`, `raw_data/jobs_skills_cleaned.parquet`, and `raw_data/jobs_skills_cleaned2.parquet` — this folder is gitignored).
3. Run `python scripts/build_assets.py` to regenerate `data/` and `models/` (ensure `data/skills.csv` and `data/skill_edges.csv` remain in `data/` for the network view).
