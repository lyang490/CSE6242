from pathlib import Path
from collections import Counter
import re
import pandas as pd
import numpy as np

NEW_PATHS = [
    Path("../raw_data/jobs_skills_cleaned.parquet"),
    Path("../raw_data/jobs_skills_cleaned2.parquet"),
]
OLD_PATH = Path("../raw_data/jobs_cleaned.csv")  # set to None if not present
DASHBOARD_PATH = Path("../data/dashboard_data.parquet")  # set to None to skip dashboard column check

CANDIDATE_SKILL_COLS = [
    "skill_content",
    "processed_text",
    "processed_tokens",
    "tokens_no_stopwords",
    "enrichment_json",
    "standardized_title",
    "clean_title",
]


def load_dataset(paths: list[Path]) -> tuple[pd.DataFrame, list[tuple[str, int, float]]]:
    frames = []
    part_stats = []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing expected file: {p.resolve()}")
        df_part = (
            pd.read_parquet(p)
            if p.suffix.lower() == ".parquet"
            else pd.read_csv(p, low_memory=False)
        )
        size_mb = p.stat().st_size / (1024 * 1024)
        part_stats.append((p.name, len(df_part), round(size_mb, 1)))
        frames.append(df_part)

    combined = pd.concat(frames, ignore_index=True)
    return combined, part_stats


df_new, part_stats = load_dataset(NEW_PATHS)

print("=== SPLIT FILE SUMMARY ===")
for name, n_rows, size_mb in part_stats:
    print(f"  {name}: {n_rows:,} rows ({size_mb:.1f} MB on disk)")

mem_gb = df_new.memory_usage(deep=True).sum() / (1024**3)
print(f"\n=== COMBINED NEW DATASET: {len(df_new):,} rows x {df_new.shape[1]} cols (~{mem_gb:.2f} GB in RAM) ===\n")


def safe_nunique(series: pd.Series):
    try:
        return series.nunique(dropna=True)
    except TypeError:
        return "unhashable (array/list)"


def safe_sample(series: pd.Series):
    valid = series.dropna()
    if valid.empty:
        return None
    val = valid.iloc[0]
    if isinstance(val, (np.ndarray, list)):
        first_item = val[0] if len(val) else None
        return f"{type(val).__name__}(len={len(val)}, first={first_item})"
    return str(val)[:60]


summary = pd.DataFrame({
    "dtype": df_new.dtypes.astype(str),
    "non_null": df_new.notna().sum(),
    "null_%": (df_new.isna().mean() * 100).round(1),
    "n_unique": [safe_nunique(df_new[c]) for c in df_new.columns],
    "sample": [safe_sample(df_new[c]) for c in df_new.columns],
})

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
print(summary.to_string())


def to_text_blob(val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    if isinstance(val, (list, np.ndarray)):
        return " ".join(str(x) for x in val if x is not None)
    return str(val)


print("\n=== SKILL & TEXT COLUMNS INSPECTION ===")
present_skill_cols = [c for c in CANDIDATE_SKILL_COLS if c in df_new.columns]
for col in present_skill_cols:
    non_null_series = df_new[col].dropna()
    print(f"\n--- Column: {col} (non-null: {len(non_null_series):,}) ---")
    for i, val in enumerate(non_null_series.head(5)):
        if isinstance(val, (list, np.ndarray)):
            preview = list(val[:25])
            print(f"  Sample {i+1} [array/list len={len(val)}]: {preview}")
        else:
            s = str(val).replace("\n", " ")
            print(f"  Sample {i+1} [len={len(s)}]: {s[:220]}")

    # Check top tokens/phrases across a sample of up to 50,000 non-null rows
    sample_vals = non_null_series.sample(n=min(50_000, len(non_null_series)), random_state=42)
    unigram_counts = Counter()
    bigram_counts = Counter()

    for val in sample_vals:
        if isinstance(val, (list, np.ndarray)):
            toks = [str(x).lower().strip() for x in val if x is not None and len(str(x).strip()) > 1]
        else:
            toks = re.findall(r"[a-z][a-z0-9+#.-]{1,}", str(val).lower())
        unigram_counts.update(toks)
        if len(toks) > 1:
            bigram_counts.update(f"{toks[j]} {toks[j+1]}" for j in range(len(toks) - 1))

    print("  Top 15 unigrams:", ", ".join(f"{k} ({v})" for k, v in unigram_counts.most_common(15)))
    print("  Top 10 bigrams: ", ", ".join(f"{k} ({v})" for k, v in bigram_counts.most_common(10)))


new_cols = set(df_new.columns)

if OLD_PATH and OLD_PATH.exists():
    df_old = (
        pd.read_parquet(OLD_PATH)
        if OLD_PATH.suffix.lower() == ".parquet"
        else pd.read_csv(OLD_PATH, nrows=5)
    )
    old_cols = set(df_old.columns)
    print(f"\n=== SCHEMA DIFF VS {OLD_PATH.name} ===")
    print("Added columns:  ", sorted(new_cols - old_cols))
    print("Removed columns:", sorted(old_cols - new_cols))
    print("Common columns: ", len(old_cols & new_cols))
elif OLD_PATH:
    print(f"\n[Note] OLD_PATH not found at {OLD_PATH.resolve()}; skipping old schema diff.")

if DASHBOARD_PATH and DASHBOARD_PATH.exists():
    df_dash = pd.read_parquet(DASHBOARD_PATH)
    dash_cols = set(df_dash.columns)
    print(f"\n=== COLUMN CHECK VS {DASHBOARD_PATH.name} ({len(df_dash):,} rows) ===")
    print("In dashboard_data but missing in new split files:", sorted(dash_cols - new_cols))
    print("In new split files but not in dashboard_data:  ", sorted(new_cols - dash_cols))