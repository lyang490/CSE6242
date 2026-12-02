import re
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
import networkx as nx

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="CSE 6242: Analysis of Skills in an Evolving Occupational Landscape",
    layout="wide",
)

st.markdown(
    """
    <style>
    div[data-testid="stLayoutWrapper"] > div[data-testid="stVerticalBlock"] {
        background-color: #FFFFFF !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stVerticalBlockBorderWrapper"] > div {
        background-color: #FFFFFF !important;
    }

    /* Make bordered cards inside horizontal rows stretch to match row height */
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"],
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > div[data-testid="stLayoutWrapper"],
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > div[data-testid="stLayoutWrapper"] > div[data-testid="stVerticalBlock"] {
        height: 100%;
    }

    /* Keep metric cards clean and uniform */
    div[data-testid="stMetric"] {
        min-height: 92px;
        justify-content: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Color Palette & Chart Styling ---
CLUSTER_PALETTE = [
    "#1E3A5F",  # Deep Navy
    "#2A9D8F",  # Teal
    "#457B9D",  # Steel Blue
    "#E76F51",  # Warm Coral
    "#6D597A",  # Muted Plum
    "#E9C46A",  # Soft Ochre
    "#52796F",  # Sage Slate
    "#8D99AE",  # Cool Gray-Blue
]
HIGHLIGHT_ACCENT = "#D97706"
CARD_BG = "#FFFFFF"
GRID_COLOR = "rgba(100, 116, 139, 0.16)"


def style_chart(fig, height=410, show_legend=True):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=20, b=12),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color="#1E293B"),
        showlegend=show_legend,
        legend_title_text="",
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
    )
    return fig


def natural_cluster_sort_key(label: str):
    match = re.search(r"(\d+)", str(label))
    return (0, int(match.group(1)), str(label)) if match else (1, 0, str(label))


@st.cache_resource
def get_cluster_tfidf_index(_df: pd.DataFrame, _tfidf):
    id_label_df = (
        _df[["cluster_id", "cluster_label"]]
        .dropna(subset=["cluster_id", "cluster_label"])
        .drop_duplicates(subset=["cluster_id"])
        .sort_values("cluster_id")
    )
    cluster_ids = id_label_df["cluster_id"].astype(int).tolist()
    id_to_label = dict(
        zip(cluster_ids, id_label_df["cluster_label"].astype(str).tolist())
    )

    text_col = "skill_content" if "skill_content" in _df.columns else "clean_title"
    sample_df = _df if len(_df) <= 40_000 else _df.sample(n=40_000, random_state=76)
    X = _tfidf.transform(sample_df[text_col].fillna("").astype(str).tolist())
    row_cids = sample_df["cluster_id"].to_numpy()

    centers = np.vstack([
        X[row_cids == cid].mean(axis=0).A1
        if np.any(row_cids == cid)
        else np.zeros(_tfidf.max_features or X.shape[1], dtype=np.float32)
        for cid in cluster_ids
    ])
    return centers, id_to_label


def find_closest_cluster_tfidf(
    user_skills_text: str,
    tfidf_vectorizer,
    cluster_centers: np.ndarray,
    id_to_label: dict[int, str],
) -> tuple[str | None, float]:
    if not user_skills_text or not user_skills_text.strip():
        return None, 0.0

    user_vec = tfidf_vectorizer.transform([user_skills_text])
    if user_vec.nnz == 0:
        return None, 0.0

    sims = cosine_similarity(user_vec, cluster_centers)[0]
    best_idx = int(np.argmax(sims))
    ordered_ids = sorted(id_to_label.keys())
    best_cid = ordered_ids[best_idx]
    return id_to_label[best_cid], float(sims[best_idx])

@st.cache_data(show_spinner=False)
def project_user_skills(user_skills_text: str, _tfidf, _pca) -> tuple[float, float, bool]:
    if not user_skills_text or not user_skills_text.strip():
        return 0.0, 0.0, False
    vec = _tfidf.transform([user_skills_text])
    has_hit = bool(vec.nnz > 0)
    coords = _pca.transform(vec.toarray())
    return float(coords[0, 0]), float(coords[0, 1]), has_hit

@st.cache_resource
def load_skill_network_assets():
    nodes_df = pd.read_csv("data/skills.csv")
    edges_df = pd.read_csv("data/skill_edges.csv")

    G = nx.Graph()
    for _, row in nodes_df.iterrows():
        sid = int(row["skill_id"])
        G.add_node(
            sid,
            skill=str(row["skill"]),
            category=str(row.get("category", "")),
            cluster_id=int(row["skill_cluster"]) if pd.notna(row.get("skill_cluster")) else -1,
            cluster_name=str(row.get("skill_cluster_name", "Other")),
            postings=int(row["postings"]) if pd.notna(row.get("postings")) else 0,
            median_with=float(row["median_with"]) if pd.notna(row.get("median_with")) else np.nan,
            adj_premium=float(row["adj_premium"]) if pd.notna(row.get("adj_premium")) else np.nan,
            top_titles=str(row.get("top_titles", "")),
        )

    for _, erow in edges_df.iterrows():
        u = int(erow["skill_id_a"])
        v = int(erow["skill_id_b"])
        if G.has_node(u) and G.has_node(v):
            G.add_edge(
                u,
                v,
                both=float(erow["both"]) if pd.notna(erow["both"]) else 0.0,
                lift=float(erow["lift"]) if pd.notna(erow["lift"]) else 0.0,
            )

    pos = nx.spring_layout(G, weight="lift", seed=99, k=0.45)
    return nodes_df, edges_df, G, pos

# --- Link to README ---
GITHUB_README_URL = "https://github.com/lyang490/CSE6242#readme"

st.title("Analysis of Skills in an Evolving Occupational Landscape")
st.markdown(
    f"This interactive dashboard maps job postings into semantic skill neighborhoods using TF-IDF, PCA, and K-Means clustering "
    f"to show where your current skill set sits in the market and which missing skills carry the strongest salary premium. "
    f"Enter your skills and filters in the sidebar to benchmark your target role pool. "
    f"([View full methodology & user guide in our GitHub README ↗]({GITHUB_README_URL}))"
)

EDUCATION_DISPLAY_ORDER = [
    "Doctorate / PhD",
    "Master's Degree",
    "Bachelor's Degree",
    "Associate's Degree",
    "Vocational / Certificate",
    "High School / GED",
    "No Degree Required",
    "Other / Unspecified",
]

BOILERPLATE_TERMS = {
    "experience", "years", "year", "work", "working", "team", "teams",
    "ability", "strong", "role", "skills", "skill", "knowledge", "using",
    "including", "required", "preferred", "plus", "based", "related",
    "business", "company", "client", "clients", "customer", "customers",
    "support", "management", "manage", "managing", "project", "projects",
    "data", "analysis", "analytical", "development", "develop", "design",
    "communication", "collaborate", "collaboration", "environment", "fast",
    "paced", "detail", "details", "oriented", "proven", "track", "record",
    "degree", "bachelor", "master", "phd", "equivalent", "high", "school",
}

BOILERPLATE_TERMS.update({
    "senior", "sr", "staff", "principal", "lead", "head", "director",
    "manager", "vp", "chief", "founding", "junior", "jr", "intern",
    "associate", "coordinator", "specialist", "representative", "engineer",
    "developer", "analyst", "consultant", "architect", "executive",
    "interview", "hiring", "candidate", "candidates", "apply", "application",
    "bar", "ve",
    # Screening, compliance, credentials, and non-skill prose terms
    "background", "check", "clearance", "fingerprint", "accredited",
    "program", "department", "license", "licensed", "certified",
    "certification", "compliance", "preferred", "psychologist", "school",
    "degree", "asha", "ccc", "slp", "competence", "certificate",
    "discriminate", "discrimination", "solely", "velocity", "europe",
})


# ==========================================
# LOAD PRE-COMPUTED ASSETS (Cached)
# ==========================================
@st.cache_resource
def load_assets():
    df = pd.read_parquet("data/dashboard_data.parquet")

    is_cloud = os.path.exists("/mount/src")
    if is_cloud and len(df) > 60_000:
        df = df.sample(n=60_000, random_state=76).reset_index(drop=True)

    for col in ["title", "skill_content"]:
        if col in df.columns:
            df[col] = df[col].astype("string[pyarrow]")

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
        if col in df.columns:
            df[col] = df[col].astype("category")

    if "publish_date" in df.columns:
        df["publish_date"] = pd.to_datetime(df["publish_date"], errors="coerce")

    skills_df = pd.read_csv("data/skills_table.csv")
    if "Cluster Label" in skills_df.columns:
        skills_df = skills_df.copy()
        skills_df["_sort"] = skills_df["Cluster Label"].map(natural_cluster_sort_key)
        skills_df = (
            skills_df.sort_values("_sort", ascending=True)
            .drop(columns=["_sort"])
            .reset_index(drop=True)
        )

    tfidf = joblib.load("models/tfidf_model.joblib")
    pca = joblib.load("models/pca_model.joblib")
    return df, skills_df, tfidf, pca


df, skills_df, tfidf, pca = load_assets()


# ==========================================
# HELPER FUNCTIONS: SKILL GAP & SALARY LIFT
# ==========================================
def parse_user_skill_tokens(text: str) -> set[str]:
    cleaned = re.sub(r"[^a-z0-9+#.\s-]", " ", text.lower())
    raw_tokens = [t.strip(".-") for t in cleaned.split() if len(t.strip(".-")) > 1]
    tokens = set(raw_tokens)
    for i in range(len(raw_tokens) - 1):
        tokens.add(f"{raw_tokens[i]} {raw_tokens[i + 1]}")
    return tokens


@st.cache_data(show_spinner=False)
def compute_salary_lift(
    texts: tuple[str, ...],
    salaries: tuple[float, ...],
    user_skills_text: str,
    boilerplate: frozenset[str] = frozenset(BOILERPLATE_TERMS),
    min_postings: int = 25,
    top_k: int = 12,
) -> pd.DataFrame:
    if len(texts) < min_postings:
        return pd.DataFrame()

    sal_arr = np.asarray(salaries, dtype=float)
    valid_mask = np.isfinite(sal_arr) & (sal_arr >= 15_000) & (sal_arr <= 1_000_000)
    if valid_mask.sum() < min_postings * 2:
        return pd.DataFrame()

    sub_texts = [texts[i] for i in np.where(valid_mask)[0]]
    sub_sal = sal_arr[valid_mask]
    n_total = len(sub_sal)

    vec = CountVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        min_df=max(min_postings, int(n_total * 0.003)),
        max_features=1500,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9+#.-]{1,}\b",
    )
    try:
        X = vec.fit_transform(sub_texts).tocsr()
    except ValueError:
        return pd.DataFrame()

    vocab = vec.get_feature_names_out()
    user_tokens = parse_user_skill_tokens(user_skills_text)

    rows = []
    for idx, term in enumerate(vocab):
        parts = term.split()
        if all(p in boilerplate for p in parts):
            continue
        if term in user_tokens or any(p in user_tokens for p in parts if len(p) > 2):
            continue

        col_nnz = X[:, idx].nonzero()[0]
        n_with = int(col_nnz.size)
        n_without = int(n_total - n_with)
        if n_with < min_postings or n_without < min_postings:
            continue

        with_mask = np.zeros(n_total, dtype=bool)
        with_mask[col_nnz] = True

        med_with = float(np.median(sub_sal[with_mask]))
        med_without = float(np.median(sub_sal[~with_mask]))
        lift = med_with - med_without

        rows.append({
            "Skill": term,
            "Demand (%)": round(n_with / n_total * 100, 1),
            "Postings (n)": n_with,
            "Median With ($)": round(med_with, 0),
            "Median Without ($)": round(med_without, 0),
            "Salary Lift ($)": round(lift, 0),
        })

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    positive_out = out[out["Salary Lift ($)"] > 0]
    if not positive_out.empty:
        return (
            positive_out.sort_values(by=["Salary Lift ($)", "Demand (%)"], ascending=[False, False])
            .head(top_k)
            .reset_index(drop=True)
        )

    return (
        out.sort_values(by=["Demand (%)", "Salary Lift ($)"], ascending=[False, False])
        .head(top_k)
        .reset_index(drop=True)
    )

@st.cache_data(show_spinner=False)
def cached_salary_lift_for_pool(
    pool_signature: tuple,
    texts: tuple[str, ...],
    salaries: tuple[float, ...],
    user_skills_text: str,
    boilerplate: frozenset[str],
    min_postings: int,
    top_k: int = 12,
) -> pd.DataFrame:
    _ = pool_signature
    return compute_salary_lift(
        texts=texts,
        salaries=salaries,
        user_skills_text=user_skills_text,
        boilerplate=boilerplate,
        min_postings=min_postings,
        top_k=top_k,
    )

# ==========================================
# SIDEBAR: USER PROFILE & FILTERS
# ==========================================
st.sidebar.header("Job Seeker Profile")
user_skills_input = st.sidebar.text_area(
    "Your current skills:",
    value="python sql tableau powerbi data analysis",
    height=90,
)
min_skill_n = st.sidebar.slider(
    "Min postings per skill for lift stats:",
    min_value=10,
    max_value=150,
    value=25,
    step=5,
)

st.sidebar.markdown("---")
st.sidebar.header("Dashboard Filters")

total_postings = len(df)

require_salary = st.sidebar.checkbox(
    r"Only include postings with listed salary (\$15k–\$1M)",
    value=False,
    help="Uncheck to include all postings in the map, counts, and velocity charts even when salary is unlisted.",
)
if require_salary:
    df = df[
        df["annual_salary"].between(15_000, 1_000_000, inclusive="both")
    ]

st.sidebar.markdown("### Location, Role & Education")

if "country" in df.columns:
    countries = sorted(df["country"].dropna().unique().tolist())
    selected_countries = st.sidebar.multiselect(
        "Country:", options=countries, default=[], placeholder="All countries"
    )
    if selected_countries:
        df = df[df["country"].isin(selected_countries)]

if "state" in df.columns:
    states = sorted(df["state"].dropna().unique().tolist())
    selected_states = st.sidebar.multiselect(
        "State / Region:", options=states, default=[], placeholder="All states"
    )
    if selected_states:
        df = df[df["state"].isin(selected_states)]

if "city" in df.columns:
    cities = sorted(df["city"].dropna().unique().tolist())
    selected_cities = st.sidebar.multiselect(
        "City:", options=cities, default=[], placeholder="All cities"
    )
    if selected_cities:
        df = df[df["city"].isin(selected_cities)]

if "role_level" in df.columns:
    role_levels = sorted(df["role_level"].dropna().unique().tolist())
    selected_role_levels = st.sidebar.multiselect(
        "Role Level:", options=role_levels, default=[], placeholder="All role levels"
    )
    if selected_role_levels:
        df = df[df["role_level"].isin(selected_role_levels)]

if "primary_dept" in df.columns:
    depts = sorted(df["primary_dept"].dropna().unique().tolist())
    selected_depts = st.sidebar.multiselect(
        "Primary Department:", options=depts, default=[], placeholder="All departments"
    )
    if selected_depts:
        df = df[df["primary_dept"].isin(selected_depts)]

if "experience_years" in df.columns:
    exp_series = pd.to_numeric(df["experience_years"], errors="coerce")
    valid_exp = exp_series.dropna()
    if not valid_exp.empty:
        min_exp = float(np.floor(valid_exp.min()))
        max_exp = float(np.ceil(valid_exp.max()))
        if min_exp < max_exp:
            exp_range = st.sidebar.slider(
                "Years of Experience:",
                min_value=min_exp,
                max_value=max_exp,
                value=(min_exp, max_exp),
                step=1.0,
            )
            include_unlisted_exp = st.sidebar.checkbox(
                "Include postings without listed experience", value=True
            )
            in_exp_range = exp_series.between(exp_range[0], exp_range[1], inclusive="both")
            df = (
                df[in_exp_range | exp_series.isna()]
                if include_unlisted_exp
                else df[in_exp_range]
            )

edu_col = "highest_education" if "highest_education" in df.columns else "education_type"
if edu_col in df.columns:
    present_edu = set(df[edu_col].dropna().unique())
    edu_levels = [lvl for lvl in EDUCATION_DISPLAY_ORDER if lvl in present_edu] + sorted(
        present_edu - set(EDUCATION_DISPLAY_ORDER)
    )
    selected_edu = st.sidebar.multiselect(
        "Highest Education Level:",
        options=edu_levels,
        default=[],
        placeholder="All education levels",
    )
    if selected_edu:
        df = df[df[edu_col].isin(selected_edu)]

st.sidebar.caption(f"Showing **{len(df):,}** of {total_postings:,} postings")

if df.empty:
    st.warning("No job postings match the current filter selection. Try broadening your filters.")
    st.stop()

sorted_clusters = sorted(
    df["cluster_label"].dropna().unique().tolist(),
    key=natural_cluster_sort_key,
)

# ==========================================
# USER PROJECTION & TARGET CLUSTER SELECTION
# ==========================================
ux, uy, has_vocab_hit = project_user_skills(user_skills_input, tfidf, pca)

if not has_vocab_hit and user_skills_input.strip():
    st.caption(
        "None of your entered terms matched the indexed vocabulary—try adding common tools or skills (e.g., `sql`, `python`, `power bi`, `aws`)."
    )

cluster_centers, id_to_label = get_cluster_tfidf_index(df, tfidf)
tfidf_cluster, best_sim = find_closest_cluster_tfidf(
    user_skills_input, tfidf, cluster_centers, id_to_label
)

if tfidf_cluster is not None and tfidf_cluster in sorted_clusters:
    nearest_cluster = tfidf_cluster
    nearest_share = (df["cluster_label"] == nearest_cluster).mean() * 100.0
    nearest_caption = f"Cosine sim: {best_sim:.2f} · {nearest_share:.0f}% of pool"
else:
    dists = np.hypot(
        df["pca_x"].to_numpy() - ux,
        df["pca_y"].to_numpy() - uy,
    )
    k = min(50, len(df))
    nearest_idx = np.argpartition(dists, k - 1)[:k]
    neighbor_counts = df.iloc[nearest_idx]["cluster_label"].value_counts()
    nearest_cluster = neighbor_counts.index[0]
    nearest_share = neighbor_counts.iloc[0] / k * 100
    nearest_caption = f"{nearest_share:.0f}% of {k} nearest 2D postings"

clean_sal_df = df[
    (df["annual_salary"] >= 15_000) & (df["annual_salary"] <= 1_000_000)
]
cluster_medians = (
    clean_sal_df.groupby("cluster_label")["annual_salary"]
    .median()
    .sort_values(ascending=False)
)

ordered_cluster_options = sorted(
    cluster_medians.index.tolist(),
    key=natural_cluster_sort_key,
)
target_options = ["All Filtered Postings"] + ordered_cluster_options

default_target_idx = (
    target_options.index(nearest_cluster)
    if nearest_cluster in target_options
    else 0
)

with st.container(border=True):
    st.subheader("Interactive Skill Domain Co-Occurrence Network")
    st.caption(
        "Macro view of how the 110 tracked skills group into 5 skill domains and connect across job postings. "
        "**Pairwise lift** measures how much more (or less) often they appear together than expected by chance if independent (>1.0 = stronger pairing than random chance). "
        "**Co-occurring postings** counts how often two skills appear together in the same posting. "
        "Hover any node to inspect its skill domain, posting count, median salary with skill, and top job titles."
    )

    nodes_df, edges_df, G, pos = load_skill_network_assets()
    cluster_names = sorted(nodes_df["skill_cluster_name"].dropna().unique().tolist())

    selected_net_clusters = st.multiselect(
        "Filter Domain Clusters:",
        options=cluster_names,
        default=cluster_names,
        help="Show or hide nodes belonging to specific macro skill domains.",
    )

    net_c1, net_c2 = st.columns([1.5, 1.5])
    with net_c1:
        max_lift = float(edges_df["lift"].max()) if not edges_df.empty else 10.0
        min_lift = st.slider(
            "Minimum Pairwise Lift:",
            min_value=1.0,
            max_value=round(min(max_lift, 25.0), 1),
            value=3.0,
            step=0.5,
            help="Lift = observed co-occurrence rate divided by expected rate if the two skills appeared independently. Higher values highlight specialized pairings.",
        )
    with net_c2:
        min_both = st.number_input(
            "Min Co-Occurring Postings:",
            min_value=100,
            max_value=5000,
            value=300,
            step=100,
            help="Minimum number of job postings containing both skills for an edge to appear.",
        )

    active_nodes = [
        n for n, attr in G.nodes(data=True)
        if attr["cluster_name"] in selected_net_clusters
    ]
    sub_G = G.subgraph(active_nodes).copy()
    edges_to_keep = [
        (u, v) for u, v, d in sub_G.edges(data=True)
        if d.get("lift", 0.0) >= min_lift and d.get("both", 0.0) >= min_both
    ]
    sub_G.remove_edges_from([e for e in sub_G.edges() if e not in set(edges_to_keep)])

    edge_x, edge_y = [], []
    for u, v in sub_G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=0.9, color="rgba(148, 163, 184, 0.35)"),
        hoverinfo="none",
        showlegend=False,
    )

    net_palette = {
        "Tech and Data": "#1E3A5F",
        "Business and Corporate": "#2A9D8F",
        "Healthcare and Education": "#E76F51",
        "Legal": "#6D597A",
        "Frontline and Trades": "#D97706",
    }

    node_traces = []
    for cname in selected_net_clusters:
        c_nodes = [n for n, attr in sub_G.nodes(data=True) if attr["cluster_name"] == cname]
        if not c_nodes:
            continue
        xs = [pos[n][0] for n in c_nodes]
        ys = [pos[n][1] for n in c_nodes]
        sizes = [
            max(10, min(34, 8 + np.sqrt(max(sub_G.nodes[n]["postings"], 1)) * 0.22))
            for n in c_nodes
        ]
        hover_texts = [
            (
                f"<b>{sub_G.nodes[n]['skill']}</b><br>"
                f"Skill Domain: {sub_G.nodes[n]['cluster_name']}<br>"
                f"Postings: {sub_G.nodes[n]['postings']:,}<br>"
                f"Median Salary (w/ skill): ${sub_G.nodes[n]['median_with']:,.0f}"
                if pd.notna(sub_G.nodes[n]["median_with"])
                else f"<b>{sub_G.nodes[n]['skill']}</b><br>Skill Domain: {sub_G.nodes[n]['cluster_name']}<br>Postings: {sub_G.nodes[n]['postings']:,}"
            )
            for n in c_nodes
        ]
        node_traces.append(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                name=cname,
                text=[sub_G.nodes[n]["skill"] for n in c_nodes],
                textposition="top center",
                textfont=dict(size=9, color="#334155"),
                hovertext=hover_texts,
                hoverinfo="text",
                marker=dict(
                    size=sizes,
                    color=net_palette.get(cname, "#457B9D"),
                    line=dict(width=1.2, color="#FFFFFF"),
                    opacity=0.9,
                ),
            )
        )

    fig_net = go.Figure(data=[edge_trace] + node_traces)
    fig_net.update_layout(
        height=470,
        margin=dict(l=12, r=12, t=16, b=12),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color="#1E293B"),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        legend_title_text="Skill Domain",
    )
    st.plotly_chart(fig_net, width="stretch")
    st.caption(
        "Note: This skill network is unaffected by the sidebar filters and reflects overall market co-occurrence, "
        "whereas the benchmarking and posting charts below are filtered by your sidebar criteria."
    )

top_bar_l, top_bar_r = st.columns(2)
with top_bar_l:
    with st.container(border=True):
        target_scope = st.selectbox(
            "Benchmark & Upskilling Target Pool:",
            options=target_options,
            index=default_target_idx,
            help="Pick a cluster to see missing skills and salary lifts within that market segment, or 'All Filtered Postings' across your current filters.",
        )
with top_bar_r:
    with st.container(border=True):
        st.metric(
            "Closest Cluster to Your Skills",
            nearest_cluster,
            delta=nearest_caption,
            delta_color="off",
        )
        
target_df = (
    df
    if target_scope == "All Filtered Postings"
    else df[df["cluster_label"] == target_scope]
)

skill_text_col = "skill_content" if "skill_content" in target_df.columns else "clean_title"
target_texts_series = target_df[skill_text_col].fillna("").astype(str)
target_sal_series = pd.to_numeric(target_df["annual_salary"], errors="coerce")

pool_signature = (
    target_scope,
    len(target_df),
    int(target_sal_series.notna().sum()),
    round(float(target_sal_series.dropna().sum()), 2) if target_sal_series.notna().any() else 0.0,
    int(pd.util.hash_pandas_object(target_texts_series, index=False).sum()),
)

lift_df = cached_salary_lift_for_pool(
    pool_signature=pool_signature,
    texts=tuple(target_texts_series.tolist()),
    salaries=tuple(target_sal_series.fillna(np.nan).astype(float).tolist()),
    user_skills_text=user_skills_input,
    boilerplate=frozenset(BOILERPLATE_TERMS),
    min_postings=min_skill_n,
    top_k=12,
)

# Top KPI summary row
target_clean_sal = target_df[
    (target_df["annual_salary"] >= 15_000) & (target_df["annual_salary"] <= 1_000_000)
]["annual_salary"]
med_target_sal = float(target_clean_sal.median()) if not target_clean_sal.empty else np.nan
top_skill_row = lift_df.iloc[0] if not lift_df.empty else None

k1, k2, k3, k4 = st.columns(4)
with k1:
    with st.container(border=True):
        st.metric(
            "Target Pool Postings",
            f"{len(target_df):,}",
            delta=f"{len(target_clean_sal):,} with listed salary",
            delta_color="off",
        )
with k2:
    with st.container(border=True):
        st.metric(
            "Target Pool Median Salary",
            f"${med_target_sal:,.0f}" if np.isfinite(med_target_sal) else "N/A",
        )
with k3:
    with st.container(border=True):
        st.metric(
            "#1 Highest-Lift Missing Skill",
            str(top_skill_row["Skill"]).title() if top_skill_row is not None else "None found",
        )
with k4:
    with st.container(border=True):
        st.metric(
            "Top Skill Median Lift",
            f"+${top_skill_row['Salary Lift ($)']:,.0f}" if top_skill_row is not None else "—",
        )

# ==========================================
# ROW 1: SALARY LIFT & UPSKILLING ACTIONABLES
# ==========================================
r1_left, r1_right = st.columns(2)

with r1_left:
    with st.container(border=True):
        st.subheader("Median Salary Lift from Missing Skills")
        st.caption(
            "Compares the median salary of target-pool postings mentioning each missing skill against postings without it. "
            "Longer bars indicate a stronger pay premium; darker teal reflects higher market demand."
        )
        if not lift_df.empty and (lift_df["Salary Lift ($)"] <= 0).all():
            st.caption(
                "No single missing skill beat the baseline median here—showing top market-demand terms instead."
            )
        if not lift_df.empty:
            plot_lift = lift_df.sort_values("Salary Lift ($)", ascending=True)
            fig_lift = px.bar(
                plot_lift,
                x="Salary Lift ($)",
                y="Skill",
                orientation="h",
                color="Demand (%)",
                color_continuous_scale="Teal",
                hover_data={
                    "Demand (%)": ":.1f",
                    "Postings (n)": ":,",
                    "Median With ($)": ":$,.0f",
                    "Median Without ($)": ":$,.0f",
                    "Salary Lift ($)": ":+$,.0f",
                },
                labels={"Salary Lift ($)": "Median Salary Lift (+USD)", "Skill": "Missing Skill"},
            )
            style_chart(fig_lift, height=420, show_legend=True)
            fig_lift.update_layout(xaxis_tickformat="+$,.0f")
            st.plotly_chart(fig_lift, width='stretch')
        else:
            st.info(
                "Not enough postings met the minimum sample threshold for skill lift calculation "
                "under this filter/target combination. Try widening filters or lowering the min postings slider."
            )

with r1_right:
    with st.container(border=True):
        st.subheader("Upskilling Actionables Table")
        st.caption(
            "Ranked breakdown of your top missing skills in the selected pool. "
            "Compare Demand (%) and Postings (n) against Median With vs. Median Without to weigh reach versus pay lift."
        )
        if not lift_df.empty:
            display_lift = lift_df.copy()
            display_lift["Skill"] = display_lift["Skill"].str.title()
            st.dataframe(
                display_lift,
                width='stretch',
                hide_index=True,
                height=420,
                column_config={
                    "Demand (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "Postings (n)": st.column_config.NumberColumn(format="%d"),
                    "Median With ($)": st.column_config.NumberColumn(format="$%,.0f"),
                    "Median Without ($)": st.column_config.NumberColumn(format="$%,.0f"),
                    "Salary Lift ($)": st.column_config.NumberColumn(format="+$%,.0f"),
                },
            )
        else:
            st.caption("No actionable skill gaps to display for the current selection.")

# ==========================================
# ROW 2: POSITION VS. LIFT VS. DEMAND TRADE-OFF
# ==========================================
r2_left, r2_right = st.columns(2)

with r2_left:
    with st.container(border=True):
        st.subheader("Skill Neighborhood & Your Position")
        st.caption(
            "2D PCA projection of job postings grouped into K-Means skill clusters. "
            "The star marks where your entered skills project, proximity to a cluster signals strong skill alignment."
        )
        max_scatter_pts = 25_000
        if len(df) > max_scatter_pts:
            scatter_df = df.sample(n=max_scatter_pts, random_state=42)
            st.caption(f"Showing a representative sample of {max_scatter_pts:,} of {len(df):,} postings for faster rendering.")
        else:
            scatter_df = df

        fig_scatter = px.scatter(
            scatter_df,
            x="pca_x",
            y="pca_y",
            color="cluster_label",
            category_orders={"cluster_label": sorted_clusters},
            hover_data={"title": True, "annual_salary": ":$,.0f", "pca_x": False, "pca_y": False},
            opacity=0.38,
            render_mode="webgl",
            color_discrete_sequence=CLUSTER_PALETTE,
            labels={"pca_x": "Semantic Component 1", "pca_y": "Semantic Component 2"},
        )
        fig_scatter.add_trace(
            go.Scatter(
                x=[ux],
                y=[uy],
                mode="markers",
                marker=dict(
                    size=20,
                    color=HIGHLIGHT_ACCENT,
                    symbol="star",
                    line=dict(width=1.8, color="#0F172A"),
                ),
                name="YOU ARE HERE",
                hovertemplate=f"<b>YOU ARE HERE</b><br>Skills: {user_skills_input}<extra></extra>",
            )
        )
        fig_scatter.add_annotation(
            x=ux,
            y=uy,
            text="<b>YOU ARE HERE</b>",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=1.8,
            arrowcolor="#0F172A",
            ax=0,
            ay=-34,
            bgcolor="#FFFFFF",
            bordercolor="#0F172A",
            borderwidth=1.5,
            borderpad=3,
            font=dict(size=11, color="#0F172A"),
        )
        fig_scatter.data = (fig_scatter.data[-1],) + fig_scatter.data[:-1]
        style_chart(fig_scatter, height=410, show_legend=True)
        st.plotly_chart(fig_scatter, width='stretch')

with r2_right:
    with st.container(border=True):
        st.subheader("Salary Lift vs. Market Demand")
        st.caption(
            "Maps each missing skill's share of target postings (x-axis) against its median salary lift (y-axis). "
            "Skills toward the upper-right offer both broad employer demand and meaningful pay upside."
        )
        if not lift_df.empty:
            fig_quad = px.scatter(
                lift_df,
                x="Demand (%)",
                y="Salary Lift ($)",
                size="Postings (n)",
                text="Skill",
                color="Salary Lift ($)",
                color_continuous_scale="Teal",
                hover_data={"Median With ($)": ":$,.0f", "Postings (n)": ":,"},
                labels={
                    "Demand (%)": "Share of Target Postings Mentioning Skill (%)",
                    "Salary Lift ($)": "Median Salary Lift (+USD)",
                },
            )
            fig_quad.update_traces(textposition="top center", textfont_size=11)
            style_chart(fig_quad, height=410, show_legend=True)
            fig_quad.update_layout(yaxis_tickformat="+$,.0f")
            st.plotly_chart(fig_quad, width='stretch')
        else:
            st.info("Add a broader filter scope to plot the Salary Lift vs. Demand matrix.")

# ==========================================
# ROW 3: CLEAN SALARY BANDS & MARKET VELOCITY
# ==========================================
r3_left, r3_right = st.columns(2)

with r3_left:
    with st.container(border=True):
        st.subheader(r"Compensation Bands (Outlier-Trimmed \$15k–\$1M)")
        st.caption(
            "Shows the 2nd–98th percentile salary distribution by cluster (box = 25th–75th percentile, line = median). "
            "Compare box positions and widths to spot higher-paying skill neighborhoods."
        )
        sal_trimmed = df[
            (df["annual_salary"] >= 15_000) & (df["annual_salary"] <= 1_000_000)
        ]
        if not sal_trimmed.empty:
            q_lo = sal_trimmed["annual_salary"].quantile(0.02)
            q_hi = sal_trimmed["annual_salary"].quantile(0.98)
            sal_plot = sal_trimmed[
                (sal_trimmed["annual_salary"] >= q_lo) & (sal_trimmed["annual_salary"] <= q_hi)
            ]
            fig_sal = px.box(
                sal_plot,
                x="annual_salary",
                y="cluster_label",
                color="cluster_label",
                category_orders={"cluster_label": sorted_clusters},
                color_discrete_sequence=CLUSTER_PALETTE,
                labels={"annual_salary": "Annualized Salary (USD)", "cluster_label": "Cluster"},
            )
            style_chart(fig_sal, height=390, show_legend=False)
            fig_sal.update_traces(
                hoverinfo="skip",
                hovertemplate=None,
            )
            fig_sal.update_layout(
                xaxis_tickformat="$,.0f",
                hovermode=False,
            )
            st.plotly_chart(fig_sal, width='stretch')
        else:
            st.info("No salary records within $15k–$1M for the active filters.")

with r3_right:
    with st.container(border=True):
        st.subheader("Weekly Hiring Velocity by Skill Clusters")
        st.caption(
            "Tracks weekly posting counts over time for each cluster under your active filters. "
            "Use this trend to see whether hiring activity in a skill group is rising, flat, or pulling back."
        )
        time_df = df.dropna(subset=["publish_date"])
        if not time_df.empty:
            weeks = time_df["publish_date"].dt.to_period("W").dt.start_time
            weekly_counts = (
                time_df.groupby([weeks.rename("week"), "cluster_label"], observed=False)
                .size()
                .reset_index(name="count")
            )
            fig_vel = px.line(
                weekly_counts,
                x="week",
                y="count",
                color="cluster_label",
                category_orders={"cluster_label": sorted_clusters},
                color_discrete_sequence=CLUSTER_PALETTE,
                labels={"week": "Published Week", "count": "Weekly Postings"},
            )
            style_chart(fig_vel, height=390, show_legend=True)
            st.plotly_chart(fig_vel, width='stretch')
        else:
            st.info("No valid publication dates available for the active filters.")

# ==========================================
# REFERENCE TABLE: CLUSTER TOP SKILLS
# ==========================================
with st.container(border=True):
    st.subheader("Cluster Skill Reference")
    st.caption(
        "Summarizes the top defining terms for each K-Means cluster to help translate cluster numbers into role domains."
    )
    st.dataframe(
        skills_df[["Cluster Label", "Top Skills"]],
        width='stretch',
        hide_index=True,
    )