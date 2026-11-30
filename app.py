import re
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import CountVectorizer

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
})


# ==========================================
# LOAD PRE-COMPUTED ASSETS (Cached)
# ==========================================
@st.cache_resource
def load_assets():
    df = pd.read_parquet("data/dashboard_data.parquet")
    skills_df = pd.read_csv("data/skills_table.csv")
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


def natural_cluster_sort_key(label: str):
    match = re.search(r"(\d+)", str(label))
    return (0, int(match.group(1)), str(label)) if match else (1, 0, str(label))


@st.cache_data(show_spinner=False)
def compute_salary_lift(
    texts: tuple[str, ...],
    salaries: tuple[float, ...],
    user_skills_text: str,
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
        min_df=max(5, int(n_total * 0.01)),
        max_features=600,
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
        if all(p in BOILERPLATE_TERMS for p in parts):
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

filtered_df = df.copy()

require_salary = st.sidebar.checkbox(
    r"Only include postings with listed salary (\$15k–\$1M)",
    value=False,
    help="Uncheck to include all postings in the map, counts, and velocity charts even when salary is unlisted.",
)
if require_salary:
    filtered_df = filtered_df[
        filtered_df["annual_salary"].between(15_000, 1_000_000, inclusive="both")
    ]

st.sidebar.markdown("### Location, Role & Education")

if "country" in filtered_df.columns:
    countries = sorted(filtered_df["country"].dropna().unique().tolist())
    selected_countries = st.sidebar.multiselect(
        "Country:", options=countries, default=[], placeholder="All countries"
    )
    if selected_countries:
        filtered_df = filtered_df[filtered_df["country"].isin(selected_countries)]

if "state" in filtered_df.columns:
    states = sorted(filtered_df["state"].dropna().unique().tolist())
    selected_states = st.sidebar.multiselect(
        "State / Region:", options=states, default=[], placeholder="All states"
    )
    if selected_states:
        filtered_df = filtered_df[filtered_df["state"].isin(selected_states)]

if "city" in filtered_df.columns:
    cities = sorted(filtered_df["city"].dropna().unique().tolist())
    selected_cities = st.sidebar.multiselect(
        "City:", options=cities, default=[], placeholder="All cities"
    )
    if selected_cities:
        filtered_df = filtered_df[filtered_df["city"].isin(selected_cities)]

if "role_level" in filtered_df.columns:
    role_levels = sorted(filtered_df["role_level"].dropna().unique().tolist())
    selected_role_levels = st.sidebar.multiselect(
        "Role Level:", options=role_levels, default=[], placeholder="All role levels"
    )
    if selected_role_levels:
        filtered_df = filtered_df[filtered_df["role_level"].isin(selected_role_levels)]

if "primary_dept" in filtered_df.columns:
    depts = sorted(filtered_df["primary_dept"].dropna().unique().tolist())
    selected_depts = st.sidebar.multiselect(
        "Primary Department:", options=depts, default=[], placeholder="All departments"
    )
    if selected_depts:
        filtered_df = filtered_df[filtered_df["primary_dept"].isin(selected_depts)]

if "experience_years" in filtered_df.columns:
    exp_series = pd.to_numeric(filtered_df["experience_years"], errors="coerce")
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
            filtered_df = (
                filtered_df[in_exp_range | exp_series.isna()]
                if include_unlisted_exp
                else filtered_df[in_exp_range]
            )

edu_col = "highest_education" if "highest_education" in filtered_df.columns else "education_type"
if edu_col in filtered_df.columns:
    present_edu = set(filtered_df[edu_col].dropna().unique())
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
        filtered_df = filtered_df[filtered_df[edu_col].isin(selected_edu)]

st.sidebar.caption(f"Showing **{len(filtered_df):,}** of {len(df):,} postings")

if filtered_df.empty:
    st.warning("No job postings match the current filter selection. Try broadening your filters.")
    st.stop()

sorted_clusters = sorted(
    filtered_df["cluster_label"].dropna().unique().tolist(),
    key=natural_cluster_sort_key,
)

# ==========================================
# USER PROJECTION & TARGET CLUSTER SELECTION
# ==========================================
user_vector = tfidf.transform([user_skills_input])
user_2d = pca.transform(user_vector.toarray())
ux, uy = float(user_2d[0, 0]), float(user_2d[0, 1])

dists = np.hypot(
    filtered_df["pca_x"].to_numpy() - ux,
    filtered_df["pca_y"].to_numpy() - uy,
)
k = min(50, len(filtered_df))
nearest_idx = np.argpartition(dists, k - 1)[:k]
nearest_neighbors = filtered_df.iloc[nearest_idx]

neighbor_counts = nearest_neighbors["cluster_label"].value_counts()
nearest_cluster = neighbor_counts.index[0]
nearest_share = neighbor_counts.iloc[0] / k * 100

clean_sal_df = filtered_df[
    (filtered_df["annual_salary"] >= 15_000) & (filtered_df["annual_salary"] <= 1_000_000)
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

top_bar_l, top_bar_r = st.columns([2, 1])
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
            delta=f"{nearest_share:.0f}% of {k} nearest postings",
        )

target_df = (
    filtered_df
    if target_scope == "All Filtered Postings"
    else filtered_df[filtered_df["cluster_label"] == target_scope]
)

skill_text_col = "skill_content" if "skill_content" in target_df.columns else "clean_title"
lift_df = compute_salary_lift(
    texts=tuple(target_df[skill_text_col].fillna("").astype(str).tolist()),
    salaries=tuple(target_df["annual_salary"].astype(float).tolist()),
    user_skills_text=user_skills_input,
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
            "Placeholder"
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
            st.plotly_chart(fig_lift, use_container_width=True)
        else:
            st.info(
                "Not enough postings met the minimum sample threshold for skill lift calculation "
                "under this filter/target combination. Try widening filters or lowering the min postings slider."
            )

with r1_right:
    with st.container(border=True):
        st.subheader("Upskilling Actionables Table")
        st.caption(
            "Placeholder"
        )
        if not lift_df.empty:
            display_lift = lift_df.copy()
            display_lift["Skill"] = display_lift["Skill"].str.title()
            st.dataframe(
                display_lift,
                use_container_width=True,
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
            "Placeholder"
        )
        fig_scatter = px.scatter(
            filtered_df,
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
        st.plotly_chart(fig_scatter, use_container_width=True)

with r2_right:
    with st.container(border=True):
        st.subheader("Salary Lift vs. Market Demand")
        st.caption(
            "Placeholder"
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
            st.plotly_chart(fig_quad, use_container_width=True)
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
            "Placeholder"
        )
        sal_trimmed = filtered_df[
            (filtered_df["annual_salary"] >= 15_000) & (filtered_df["annual_salary"] <= 1_000_000)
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
            fig_sal.update_layout(xaxis_tickformat="$,.0f")
            st.plotly_chart(fig_sal, use_container_width=True)
        else:
            st.info("No salary records within $15k–$1M for the active filters.")

with r3_right:
    with st.container(border=True):
        st.subheader("Weekly Hiring Velocity by Skill Clusters")
        st.caption(
            "Placeholder"
        )
        time_df = filtered_df.dropna(subset=["publish_date"]).copy()
        if not time_df.empty:
            time_df["week"] = time_df["publish_date"].dt.to_period("W").apply(lambda r: r.start_time)
            weekly_counts = time_df.groupby(["week", "cluster_label"]).size().reset_index(name="count")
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
            st.plotly_chart(fig_vel, use_container_width=True)
        else:
            st.info("No valid publication dates available for the active filters.")

# ==========================================
# REFERENCE TABLE: CLUSTER TOP SKILLS
# ==========================================
with st.container(border=True):
    st.subheader("Cluster Skill Reference")
    st.caption(
        "Placeholder"
    )
    ordered_skills_df = skills_df.copy()
    ordered_skills_df["_sort_key"] = ordered_skills_df["Cluster Label"].map(natural_cluster_sort_key)
    ordered_skills_df = (
        ordered_skills_df.sort_values("_sort_key", ascending=True)
        .drop(columns=["_sort_key"])
        .reset_index(drop=True)
    )
    st.dataframe(
        ordered_skills_df[["Cluster Label", "Top Skills"]],
        use_container_width=True,
        hide_index=True,
    )