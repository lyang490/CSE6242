import os
import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# ==========================================
# CONFIGURATION
# ==========================================
RAW_DATA_PATH = 'raw_data/jobs_cleaned.csv'
USE_SUBSET = False   # Set True to sample 10k-row sample
RANDOM_SEED = 76

# ==========================================
# 1. LOAD & FILTER RAW DATA
# ==========================================
if not os.path.exists(RAW_DATA_PATH):
    print(f"Missing {RAW_DATA_PATH}.")
    print("Download jobs_cleaned.csv from the team shared drive and place it in 'raw_data/' to re-run.")
    sys.exit(1)

print(f"Loading raw dataset from {RAW_DATA_PATH}...")
df = pd.read_csv(RAW_DATA_PATH, low_memory=False)
print(f"Total raw rows: {len(df):,}")

# Filter for rows where the salary column is NOT blank (~40k rows)
df = df.dropna(subset=['salary']).copy()
print(f"Rows with non-null salary: {len(df):,}")

# Optional: Grab a 10,000-row random sample for fast prototyping
if USE_SUBSET:
    df = df.sample(n=10000, random_state=RANDOM_SEED).copy()
    print(f"Subsetting to {len(df):,} rows (seed={RANDOM_SEED}).")

# 2. Fit TF-IDF, PCA, and K-Means
print("Running TF-IDF, PCA, and K-Means...")
tfidf = TfidfVectorizer(stop_words='english', max_features=1000)
X_tfidf = tfidf.fit_transform(df['clean_content'].fillna(''))

pca = PCA(n_components=2, random_state=76)
embeddings_2d = pca.fit_transform(X_tfidf.toarray())
df['pca_x'] = embeddings_2d[:, 0].astype('float32')
df['pca_y'] = embeddings_2d[:, 1].astype('float32')

kmeans = KMeans(n_clusters=8, random_state=76, n_init=10)
df['cluster_id'] = kmeans.fit_predict(embeddings_2d).astype('int8')

# 3. Extract Top 5 Defining Skills per Cluster
top_clusters = df['cluster_id'].value_counts().head(6).index
cluster_labels = {c: f"Cluster {c}" for c in top_clusters}
df['cluster_label'] = df['cluster_id'].map(lambda c: cluster_labels.get(c, "Other Clusters"))

feature_names = tfidf.get_feature_names_out()
skills_data = []
for cluster in top_clusters:
    cluster_docs = np.where(df['cluster_id'] == cluster)[0]
    mean_tfidf = X_tfidf[cluster_docs].mean(axis=0).A1
    top_indices = mean_tfidf.argsort()[-5:][::-1]
    top_words = [feature_names[i] for i in top_indices]
    skills_data.append({
        'Cluster ID': int(cluster),
        'Cluster Label': cluster_labels[cluster],
        'Top Skills': ", ".join(top_words).title()
    })
skills_df = pd.DataFrame(skills_data)

# 4. Standardize Salary
def standardize_salary(row):
    try:
        val = float(row['salary'])
        pay_type = str(row['pay_type']).lower()
        if 'hour' in pay_type or (pd.isna(row['pay_type']) and val < 200):
            return val * 2080
        elif 'month' in pay_type:
            return val * 12
        return val
    except:
        return np.nan

df['annual_salary'] = df.apply(standardize_salary, axis=1).astype('float32')

# 5. Clean Dates & Locations
df['published_at'] = pd.to_datetime(df['published_at'], errors='coerce')
df['publish_date'] = df['published_at'].dt.tz_localize(None)
df['location_plot'] = df['location_standardized'].astype(str).str.split(',').str[0].str.strip()

# 6. Export Assets
out_dir = '.'
os.makedirs(os.path.join(out_dir, 'data'), exist_ok=True)
os.makedirs(os.path.join(out_dir, 'models'), exist_ok=True)

keep_cols = [
    'title', 'pca_x', 'pca_y', 'cluster_id', 'cluster_label',
    'annual_salary', 'publish_date', 'location_plot'
]
df[keep_cols].to_parquet(os.path.join(out_dir, 'data', 'dashboard_data.parquet'), index=False)
skills_df.to_csv(os.path.join(out_dir, 'data', 'skills_table.csv'), index=False)
joblib.dump(tfidf, os.path.join(out_dir, 'models', 'tfidf_model.joblib'), compress=3)
joblib.dump(pca, os.path.join(out_dir, 'models', 'pca_model.joblib'), compress=3)

print(f"Done! Assets exported to {out_dir}/data and {out_dir}/models.")