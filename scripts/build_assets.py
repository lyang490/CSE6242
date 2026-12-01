from pathlib import Path
import re
import numpy as np
import pandas as pd
import joblib
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

RAW_PARQUETS = [
    Path("../raw_data/jobs_skills_cleaned.parquet"),
    Path("../raw_data/jobs_skills_cleaned2.parquet"),
]
OUT_DIR = Path("../data")
MODEL_DIR = Path("../models")
N_CLUSTERS = 8


def extract_first_dept(val) -> str | None:
    if isinstance(val, (list, np.ndarray)):
        return str(val[0]) if len(val) > 0 and val[0] is not None else None
    if pd.isna(val):
        return None
    s = str(val).strip()
    return s if s else None


def normalize_annual_salary(df: pd.DataFrame) -> pd.Series:
    sal = pd.to_numeric(df.get("salary"), errors="coerce")
    hourly = pd.to_numeric(df.get("hourly_pay"), errors="coerce")
    pay_type = df.get("pay_type", pd.Series(index=df.index, dtype="object")).astype(str).str.lower()

    annual = sal.copy()
    is_hourly = pay_type.str.contains("hour", na=False)
    annual.loc[is_hourly & hourly.notna()] = hourly.loc[is_hourly & hourly.notna()] * 2080.0

    # Fallback if pay_type is missing but salary looks like an hourly rate
    looks_hourly = (~is_hourly) & annual.notna() & (annual < 500) & hourly.notna()
    annual.loc[looks_hourly] = hourly.loc[looks_hourly] * 2080.0
    return annual


def cluster_sort_num(label: str) -> int:
    m = re.search(r"(\d+)", str(label))
    return int(m.group(1)) if m else 999_999

CLUSTER_STOP_TERMS = {
    "work", "working", "experience", "ability", "required", "skills", "skill",
    "strong", "certain", "job", "profiles", "role", "team", "years", "year",
    "knowledge", "including", "preferred", "plus", "based", "related",
    "support", "management", "business", "company", "client", "clients",
}

DOMAIN_RULES: list[tuple[str, set[str]]] = [
    ("Hospitality & Real Estate Services", {"restaurant", "real estate", "estate", "agents", "hospitality", "food", "kitchen", "property", "properties", "leasing", "showing", "homes"}),
    ("Healthcare & Clinical Care", {"cancer", "patient", "patients", "clinical", "medical", "nursing", "nurse", "health", "healthcare", "care", "hospital", "dental", "practices"}),
    ("Automotive & Parts Operations", {"vehicle", "vehicles", "parts", "automotive", "mechanic", "service", "suspension", "bridgestone", "tire", "oil", "install", "maintenance"}),
    ("Logistics, Field & Installation", {"installation", "moving", "driver", "delivery", "fleet", "warehouse", "shipping", "freight", "routes", "build", "projects"}),
    ("Finance, Banking & Talent Acquisition", {"capital", "capitalone", "capitalone com", "capital recruiting", "position posted", "years experience", "finance", "banking"}),
    ("AI & Applied Manufacturing Tech", {"ai", "artificial intelligence", "manufacturing", "automation", "robotics", "industrial", "hardware", "supply chain"}),
    ("Data, Cloud & Software Engineering", {"data", "engineering", "technical", "software", "python", "sql", "cloud", "ml", "machine learning", "analytics", "systems", "infrastructure", "product"}),
    ("Retail & Store Operations", {"store", "retail", "merchandising", "inventory", "cashier", "shop", "visits", "store manager", "interview", "chat"}),
    ("Apparel, Brand & Global Merchandising", {"abercrombie", "fitch", "abercrombie fitch", "apparel", "fashion", "brands", "brand", "global"}),
]

DEGREE_RANK: dict[str, int] = {
    "no degree required": 0,
    "high school": 1,
    "ged": 1,
    "associate": 2,
    "associate's degree": 2,
    "bachelor": 3,
    "bachelor's degree": 3,
    "master": 4,
    "master's degree": 4,
    "mba": 4,
    "doctorate": 5,
    "phd": 5,
    "ph.d.": 5,
    "md": 5,
    "jd": 5,
}

CANONICAL_DEGREE_LABEL: dict[int, str] = {
    0: "No Degree Required",
    1: "High School / GED",
    2: "Associate's Degree",
    3: "Bachelor's Degree",
    4: "Master's Degree",
    5: "Doctorate",
}


def extract_highest_degree(val) -> str | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (list, np.ndarray)):
        raw_parts = [str(x) for x in val if x is not None]
    else:
        s = str(val).strip()
        if not s or s.lower() in {"nan", "none", "null"}:
            return None
        raw_parts = re.split(r"[;|]", s)

    tokens = [p.strip() for p in raw_parts if p and p.strip()]
    if not tokens:
        return None

    best_rank = -1
    best_label: str | None = None

    for tok in tokens:
        low = tok.lower().strip()
        rank = DEGREE_RANK.get(low)
        if rank is None:
            for key, r in DEGREE_RANK.items():
                if key in low:
                    rank = r
                    break
        if rank is not None and rank > best_rank:
            best_rank = rank
            best_label = CANONICAL_DEGREE_LABEL.get(rank, tok.title())

    return best_label if best_label is not None else tokens[-1].strip()

def name_cluster_from_top25(cid: int, top25_terms: list[str], include_prefix: bool = True) -> str:
    clean_terms = [t for t in top25_terms if t.lower() not in CLUSTER_STOP_TERMS]
    term_set = {t.lower() for t in clean_terms}

    best_label = None
    best_hits = 0
    for label, keywords in DOMAIN_RULES:
        hits = len(term_set & keywords)
        if hits > best_hits:
            best_hits = hits
            best_label = label

    if not best_label or best_hits == 0:
        fallback = " / ".join(t.title() for t in clean_terms[:3]) or "General Roles"
        best_label = fallback

    return f"Cluster {cid}: {best_label}" if include_prefix else best_label
    

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load & concatenate both split Parquets
    frames = []
    for p in RAW_PARQUETS:
        if not p.exists():
            raise FileNotFoundError(f"Missing Parquet file: {p.resolve()}")
        frames.append(pd.read_parquet(p))

    df = pd.concat(frames, ignore_index=True)

    # 2. Map & normalize fields expected by app.py
    df["annual_salary"] = normalize_annual_salary(df)

    if "published_at" in df.columns:
        df["publish_date"] = pd.to_datetime(df["published_at"], errors="coerce").dt.tz_localize(None)
    elif "publish_date" in df.columns:
        df["publish_date"] = pd.to_datetime(df["publish_date"], errors="coerce").dt.tz_localize(None)

    dept_source = (
        df["department_standardized"]
        if "department_standardized" in df.columns
        else df.get("department_list")
    )
    if dept_source is not None:
        df["primary_dept"] = dept_source.map(extract_first_dept)

    edu_source = (
        df["highest_education"]
        if "highest_education" in df.columns
        else df.get("education_type")
    )
    if edu_source is not None:
        df["highest_education"] = edu_source.map(extract_highest_degree)

    # 3. Fit TF-IDF, 2D PCA, and K-Means on skill_content
    text_col = "skill_content" if "skill_content" in df.columns else "clean_title"
    corpus = df[text_col].fillna("").astype(str)

    tfidf = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=5,
    )
    X_tfidf = tfidf.fit_transform(corpus)

    pca = PCA(n_components=2, random_state=76)
    coords_2d = pca.fit_transform(X_tfidf.toarray())
    df["pca_x"] = coords_2d[:, 0]
    df["pca_y"] = coords_2d[:, 1]

    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=76, n_init="auto")
    cluster_ids = kmeans.fit_predict(X_tfidf)
    df["cluster_id"] = cluster_ids

    # 4. Name clusters from top 25 centroid terms & build Cluster Skill Reference table (ascending)
    terms = np.array(tfidf.get_feature_names_out())
    centers = kmeans.cluster_centers_

    top25_by_cid: dict[int, list[str]] = {}
    clean_by_cid: dict[int, list[str]] = {}
    candidates: list[tuple[int, int, str]] = []

    for cid in range(N_CLUSTERS):
        top25_idx = np.argsort(centers[cid])[::-1][:25]
        top25_terms = [str(terms[i]) for i in top25_idx]
        clean_terms = [t for t in top25_terms if t.lower() not in CLUSTER_STOP_TERMS]
        term_set = {t.lower() for t in clean_terms}

        top25_by_cid[cid] = top25_terms
        clean_by_cid[cid] = clean_terms

        for domain_label, keywords in DOMAIN_RULES:
            hits = len(term_set & keywords)
            if hits > 0:
                candidates.append((hits, cid, domain_label))

    # Assign strongest (cluster, domain) matches first so every domain name is used at most once
    candidates.sort(key=lambda x: (-x[0], x[1]))
    assigned_domains: dict[int, str] = {}
    used_domains: set[str] = set()

    for hits, cid, domain_label in candidates:
        if cid not in assigned_domains and domain_label not in used_domains:
            assigned_domains[cid] = domain_label
            used_domains.add(domain_label)

    id_to_label: dict[int, str] = {}
    skill_rows = []

    for cid in range(N_CLUSTERS):
        top25_terms = top25_by_cid[cid]
        clean_terms = clean_by_cid[cid]

        base_label = assigned_domains.get(cid)
        if not base_label:
            base_label = "Specialized & General Roles"
            if base_label in used_domains:
                base_label = f"Specialized Roles ({cid})"
            used_domains.add(base_label)

        label = f"Cluster {cid}: {base_label}"
        id_to_label[cid] = label

        skill_rows.append({
            "Cluster Label": label,
            "Top Skills": ", ".join(t.title() for t in clean_terms[:10]),
            "Top 25 Terms": ", ".join(t.title() for t in top25_terms),
        })
        print(f"{label}\n  Top 25: {', '.join(top25_terms)}\n")

    df["cluster_label"] = df["cluster_id"].map(id_to_label)

    skills_df = pd.DataFrame(skill_rows)
    if not skills_df.empty and "Cluster Label" in skills_df.columns:
        skills_df["_num"] = skills_df["Cluster Label"].map(cluster_sort_num)
        skills_df = skills_df.sort_values("_num").drop(columns=["_num"]).reset_index(drop=True)

    # # 5. Drop heavy / unused columns so dashboard_data.parquet stays compact
    # drop_cols = [
    #     "embedding", "content", "raw_json", "detail_raw_json",
    #     "tokens", "tokens_no_stopwords", "processed_tokens",
    #     "removed_at", "enriched_at", "org", "via",
    # ]
    # keep_df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # col_mb = (keep_df.memory_usage(deep=True) / (1024 * 1024)).sort_values(ascending=False)
    # print("Top columns by memory (MB):")
    # print(col_mb.head(15).round(2))

    # keep_df.to_parquet(OUT_DIR / "dashboard_data.parquet", index=False)
    # skills_df.to_csv(OUT_DIR / "skills_table.csv", index=False)
    # joblib.dump(tfidf, MODEL_DIR / "tfidf_model.joblib")
    # joblib.dump(pca, MODEL_DIR / "pca_model.joblib")
    # print(f"Saved {len(keep_df):,} rows to {OUT_DIR / 'dashboard_data.parquet'}")

    # 5. Keep only columns required by app.py and optimize dtypes for size & speed
    keep_cols = [
        "title",
        "annual_salary",
        "publish_date",
        "country",
        "state",
        "city",
        "role_level",
        "experience_years",
        "primary_dept",
        "highest_education",
        "skill_content",
        "pca_x",
        "pca_y",
        "cluster_id",
        "cluster_label",
    ]
    keep_df = df[[c for c in keep_cols if c in df.columns]].copy()

    for col in keep_df.select_dtypes(include=["float64"]).columns:
        keep_df[col] = keep_df[col].astype("float32")

    if "cluster_id" in keep_df.columns:
        keep_df["cluster_id"] = pd.to_numeric(keep_df["cluster_id"], downcast="integer")

    cat_cols = [
        "cluster_label",
        "primary_dept",
        "highest_education",
        "country",
        "state",
        "city",
        "role_level",
    ]
    for col in cat_cols:
        if col in keep_df.columns:
            keep_df[col] = keep_df[col].astype("category")

    out_parquet = OUT_DIR / "dashboard_data.parquet"
    keep_df.to_parquet(out_parquet, index=False, compression="zstd")

    file_mb = out_parquet.stat().st_size / (1024 * 1024)
    mem_mb = keep_df.memory_usage(deep=True).sum() / (1024 * 1024)
    print(f"Saved {len(keep_df):,} rows ({keep_df.shape[1]} cols) to {out_parquet}")
    print(f"File size on disk: {file_mb:.2f} MB | In-memory footprint: {mem_mb:.1f} MB")

if __name__ == "__main__":
    main()