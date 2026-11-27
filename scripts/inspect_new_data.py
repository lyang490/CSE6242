import pandas as pd
import numpy as np

NEW_PATH = "../raw_data/jobs_skills_cleaned.parquet"
OLD_PATH = "../raw_data/jobs_cleaned.csv"     # set to None if you don't have it locally

df_new = pd.read_parquet(NEW_PATH) if NEW_PATH.endswith(".parquet") else pd.read_csv(NEW_PATH, low_memory=False)
print(f"=== NEW DATASET: {len(df_new):,} rows x {df_new.shape[1]} cols ===\n")

def safe_nunique(series):
    try:
        return series.nunique(dropna=True)
    except TypeError:
        return "unhashable (array/list)"

def safe_sample(series):
    valid = series.dropna()
    if valid.empty:
        return None
    val = valid.iloc[0]
    if isinstance(val, (np.ndarray, list)):
        return f"array/list(len={len(val)}, first={val[0] if len(val) else None})"
    return str(val)[:60]

summary = pd.DataFrame({
    "dtype": df_new.dtypes.astype(str),
    "non_null": df_new.notna().sum(),
    "null_%": (df_new.isna().mean() * 100).round(1),
    "n_unique": [safe_nunique(df_new[c]) for c in df_new.columns],
    "sample": [safe_sample(df_new[c]) for c in df_new.columns],
})

print(summary.to_string())

if OLD_PATH:
    df_old = pd.read_csv(OLD_PATH, nrows=5)
    old_cols, new_cols = set(df_old.columns), set(df_new.columns)
    print("\n=== SCHEMA DIFF ===")
    print("Added columns:  ", sorted(new_cols - old_cols))
    print("Removed columns:", sorted(old_cols - new_cols))