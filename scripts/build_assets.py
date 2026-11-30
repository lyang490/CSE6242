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
RAW_DATA_PATH = '../raw_data/jobs_skills_cleaned.parquet'
USE_SUBSET = False    # Set True to prototype on 10k rows
RANDOM_SEED = 76

US_STATE_TO_ABBREV = {
    'Alabama': 'AL', 'Alaska': 'AK', 'Arizona': 'AZ', 'Arkansas': 'AR',
    'California': 'CA', 'Colorado': 'CO', 'Connecticut': 'CT', 'Delaware': 'DE',
    'District of Columbia': 'DC', 'Florida': 'FL', 'Georgia': 'GA', 'Hawaii': 'HI',
    'Idaho': 'ID', 'Illinois': 'IL', 'Indiana': 'IN', 'Iowa': 'IA',
    'Kansas': 'KS', 'Kentucky': 'KY', 'Louisiana': 'LA', 'Maine': 'ME',
    'Maryland': 'MD', 'Massachusetts': 'MA', 'Michigan': 'MI', 'Minnesota': 'MN',
    'Mississippi': 'MS', 'Missouri': 'MO', 'Montana': 'MT', 'Nebraska': 'NE',
    'Nevada': 'NV', 'New Hampshire': 'NH', 'New Jersey': 'NJ', 'New Mexico': 'NM',
    'New York': 'NY', 'North Carolina': 'NC', 'North Dakota': 'ND', 'Ohio': 'OH',
    'Oklahoma': 'OK', 'Oregon': 'OR', 'Pennsylvania': 'PA', 'Rhode Island': 'RI',
    'South Carolina': 'SC', 'South Dakota': 'SD', 'Tennessee': 'TN', 'Texas': 'TX',
    'Utah': 'UT', 'Vermont': 'VT', 'Virginia': 'VA', 'Washington': 'WA',
    'West Virginia': 'WV', 'Wisconsin': 'WI', 'Wyoming': 'WY'
}

# ==========================================
# 1. LOAD RAW DATA & COMPUTE TRANSPARENCY STATS
# ==========================================
if not os.path.exists(RAW_DATA_PATH):
    print(f"Missing {RAW_DATA_PATH}.")
    print("Place the revamped dataset in 'raw_data/' and update RAW_DATA_PATH.")
    sys.exit(1)

print(f"Loading raw dataset from {RAW_DATA_PATH}...")
if RAW_DATA_PATH.endswith('.parquet'):
    df_raw = pd.read_parquet(RAW_DATA_PATH)
else:
    df_raw = pd.read_csv(RAW_DATA_PATH, low_memory=False)
print(f"Total raw rows: {len(df_raw):,}")

# Flatten department_standardized array -> single string
def extract_first(val):
    if isinstance(val, (list, np.ndarray)) and len(val) > 0:
        return str(val[0])
    return "Other"

df_raw['primary_dept'] = df_raw['department_standardized'].apply(extract_first)

# Compute Pay Transparency Summary BEFORE dropping null salaries (for Sec 4.6 visual)
df_raw['has_salary'] = df_raw['salary'].notna()
transparency_df = (
    df_raw.groupby(['ats', 'primary_dept'], as_index=False)
    .agg(total_postings=('has_salary', 'size'), with_salary=('has_salary', 'sum'))
)
transparency_df['salary_pct'] = (transparency_df['with_salary'] / transparency_df['total_postings'] * 100).round(1)

# Filter to rows with non-null salary
# df = df_raw[df_raw['has_salary']].copy()
df = df_raw.copy()
del df_raw  # Free memory immediately
print(f"Rows with non-null salary: {len(df):,}")

if USE_SUBSET:
    df = df.sample(n=10000, random_state=RANDOM_SEED).copy()
    print(f"Subsetting to {len(df):,} rows (seed={RANDOM_SEED}).")

# ==========================================
# 2. FIT TF-IDF, PCA, AND K-MEANS
#    (Placeholder until Comp Team's UMAP/HDBSCAN lands)
# ==========================================
print("Running TF-IDF, PCA, and K-Means on processed_text...")
text_col = 'processed_text' if 'processed_text' in df.columns else 'skill_content'
tfidf = TfidfVectorizer(stop_words='english', max_features=1000)
X_tfidf = tfidf.fit_transform(df[text_col].fillna(''))

pca = PCA(n_components=2, random_state=RANDOM_SEED)
embeddings_2d = pca.fit_transform(X_tfidf.toarray())
df['pca_x'] = embeddings_2d[:, 0].astype('float32')
df['pca_y'] = embeddings_2d[:, 1].astype('float32')

kmeans = KMeans(n_clusters=8, random_state=RANDOM_SEED, n_init=10)
df['cluster_id'] = kmeans.fit_predict(embeddings_2d).astype('int8')

all_clusters = df['cluster_id'].value_counts().index
cluster_labels = {c: f"Cluster {c}" for c in all_clusters}
df['cluster_label'] = df['cluster_id'].map(cluster_labels)

feature_names = tfidf.get_feature_names_out()
skills_data = []
for cluster in all_clusters:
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

# ==========================================
# 4. STANDARDIZE SALARY (Vectorized)
# ==========================================
sal = pd.to_numeric(df['salary'], errors='coerce')
pt = df['pay_type'].fillna('').astype(str).str.lower()

is_hourly = pt.str.contains('hour') | ((pt == '') & (sal < 200))
is_monthly = pt.str.contains('month')

df['annual_salary'] = np.where(
    is_hourly, sal * 2080,
    np.where(is_monthly, sal * 12, sal)
).astype('float32')

# ==========================================
# 5. CLEAN DATES, DURATION & LOCATIONS
# ==========================================
pub = pd.to_datetime(df['published_at'], errors='coerce', utc=True)
first_seen = pd.to_datetime(df['first_seen_at'], errors='coerce', utc=True)
last_seen = pd.to_datetime(df['last_seen_at'], errors='coerce', utc=True)

df['publish_date'] = pub.dt.tz_localize(None)
df['first_seen_date'] = first_seen.dt.tz_localize(None)
df['days_active'] = ((last_seen - first_seen).dt.total_seconds() / 86400.0).clip(lower=0).round(1).astype('float32')

df['location_plot'] = df['location_standardized'].astype(str).str.split(',').str[0].str.strip()
df['state_code'] = df['state'].map(US_STATE_TO_ABBREV)

# Cast numeric extras cleanly
df['experience_years'] = pd.to_numeric(df['experience_years'], errors='coerce').astype('float32')

# ==========================================
# 6. EXPORT LIGHTWEIGHT ASSETS
# ==========================================
out_dir = '../'
os.makedirs(os.path.join(out_dir, 'data'), exist_ok=True)
os.makedirs(os.path.join(out_dir, 'models'), exist_ok=True)

keep_cols = [
    # Join key & existing app.py columns
    'content_hash', 'title', 'pca_x', 'pca_y', 'cluster_id', 'cluster_label',
    'annual_salary', 'publish_date', 'location_plot',
    # New columns for upgraded visuals
    'ats', 'clean_title', 'standardized_title', 'role_level', 'primary_dept', 'city',
    'state', 'state_code', 'country', 'location_match_status',
    'experience_years', 'education_type', 'first_seen_date', 'days_active', 'highest_education', 'skill_content'
]

import re

EDUCATION_TIERS = [
    ("Doctorate / PhD", re.compile(r"\b(ph\.?d|doctor(ate)?|d\.?phil|m\.?d|j\.?d|edd|pharmd)\b", re.I)),
    ("Master's Degree", re.compile(r"\b(master('?s)?|m\.?s\.?|m\.?a\.?|mba|m\.?eng|msc|post.?graduate)\b", re.I)),
    ("Bachelor's Degree", re.compile(r"\b(bachelor('?s)?|b\.?s\.?|b\.?a\.?|b\.?eng|bsc|undergrad(uate)?)\b", re.I)),
    ("Associate's Degree", re.compile(r"\b(associate('?s)?|a\.?a\.?|a\.?s\.?|aas)\b", re.I)),
    ("Vocational / Certificate", re.compile(r"\b(vocational|certificate|certification|trade|diploma|bootcamp)\b", re.I)),
    ("High School / GED", re.compile(r"\b(high\s*school|ged|secondary)\b", re.I)),
    ("No Degree Required", re.compile(r"\bno\s*degree(\s*required)?\b", re.I)),
]

EDUCATION_DISPLAY_ORDER = [label for label, _ in EDUCATION_TIERS] + ["Other / Unspecified"]

def map_highest_education(val):
    if pd.isna(val) or str(val).strip() == "":
        return np.nan
    parts = [p.strip() for p in str(val).split(";") if p.strip()]
    for label, pattern in EDUCATION_TIERS:
        if any(pattern.search(p) for p in parts):
            return label
    return "Other / Unspecified"

df["highest_education"] = df["education_type"].apply(map_highest_education)

out_parquet = os.path.join(out_dir, 'data', 'dashboard_data.parquet')
df[keep_cols].to_parquet(out_parquet, index=False)
skills_df.to_csv(os.path.join(out_dir, 'data', 'skills_table.csv'), index=False)
transparency_df.to_csv(os.path.join(out_dir, 'data', 'pay_transparency.csv'), index=False)
joblib.dump(tfidf, os.path.join(out_dir, 'models', 'tfidf_model.joblib'), compress=3)
joblib.dump(pca, os.path.join(out_dir, 'models', 'pca_model.joblib'), compress=3)

size_mb = os.path.getsize(out_parquet) / (1024 * 1024)
print(f"Done! Exported {len(df):,} rows to {out_parquet} ({size_mb:.1f} MB).")