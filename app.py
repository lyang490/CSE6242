import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="CSE 6242: Labor Market Semantic Dashboard", layout="wide")
st.title("Labor Market Semantic Dashboard")
st.markdown("Explore skill neighborhoods, market velocity, and salary distributions across 40k+ job postings.")

# ==========================================
# LOAD PRE-COMPUTED ASSETS (Cached)
# ==========================================
@st.cache_resource
def load_assets():
    df = pd.read_parquet('data/dashboard_data.parquet')
    skills_df = pd.read_csv('data/skills_table.csv')
    tfidf = joblib.load('models/tfidf_model.joblib')
    pca = joblib.load('models/pca_model.joblib')
    return df, skills_df, tfidf, pca

df, skills_df, tfidf, pca = load_assets()

# ==========================================
# SIDEBAR: USER PROFILE & FILTERING
# ==========================================
st.sidebar.header("Job Seeker Profile")
user_skills_input = st.sidebar.text_area(
    "Enter your skills to map your market position:",
    value="python sql tableau powerbi data analysis"
)

st.sidebar.markdown("---")
st.sidebar.header("Dashboard Filters")
selected_clusters = st.sidebar.multiselect(
    "Filter by Skill Cluster:",
    options=skills_df['Cluster Label'].tolist(),
    default=skills_df['Cluster Label'].tolist()
)

if not selected_clusters:
    st.warning("Select at least one skill cluster from the sidebar to display the dashboard.")
    st.stop()

filtered_df = df[df['cluster_label'].isin(selected_clusters)].copy()

# ==========================================
# DYNAMIC USER PROJECTION
# ==========================================
user_vector = tfidf.transform([user_skills_input])
user_2d = pca.transform(user_vector.toarray())

# ==========================================
# LAYOUT: QUADRANT VISUALIZATIONS
# ==========================================
col1, col2 = st.columns(2)

# --- QUADRANT 1: Algorithm-Driven Skill Neighborhoods ---
with col1:
    st.subheader("Algorithm-Driven Skill Neighborhoods")
    
    fig_scatter = px.scatter(
        filtered_df, x='pca_x', y='pca_y', color='cluster_label',
        hover_data={'title': True, 'annual_salary': ':$,.0f', 'pca_x': False, 'pca_y': False},
        opacity=0.35,
        render_mode='webgl',
        color_discrete_sequence=px.colors.qualitative.Set1,
        labels={'pca_x': 'Semantic Component 1', 'pca_y': 'Semantic Component 2'}
    )
    
    # Top-layer SVG star marker
    fig_scatter.add_trace(go.Scatter(
        x=[user_2d[0, 0]], y=[user_2d[0, 1]],
        mode='markers',
        marker=dict(size=24, color='gold', symbol='star', line=dict(width=2.5, color='black')),
        name="YOU ARE HERE",
        hovertemplate=f"<b>YOU ARE HERE</b><br>Skills: {user_skills_input}<extra></extra>"
    ))
    
    # Top-layer callout box
    fig_scatter.add_annotation(
        x=user_2d[0, 0], y=user_2d[0, 1],
        text="<b>YOU ARE HERE</b>",
        showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=2, arrowcolor="black",
        ax=0, ay=-40,
        bgcolor="white", bordercolor="black", borderwidth=1.5, borderpad=4,
        font=dict(size=12, color="black")
    )
    
    fig_scatter.update_layout(height=450, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig_scatter, use_container_width=True)

# --- QUADRANT 2: Temporal Velocity ---
with col2:
    st.subheader("Temporal Velocity & Demand Tracking")
    
    time_df = filtered_df.dropna(subset=['publish_date']).copy()
    time_df['week'] = time_df['publish_date'].dt.to_period('W').apply(lambda r: r.start_time)
    weekly_counts = time_df.groupby(['week', 'cluster_label']).size().reset_index(name='count')
    
    fig_line = px.line(
        weekly_counts, x='week', y='count', color='cluster_label',
        color_discrete_sequence=px.colors.qualitative.Set1,
        labels={'week': 'Published Week', 'count': 'Weekly Postings'}
    )
    fig_line.update_layout(height=450, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig_line, use_container_width=True)

col3, col4 = st.columns(2)

# --- QUADRANT 3: Economic Integration (Salary) ---
with col3:
    st.subheader("Economic Integration: Salary Distributions")
    
    valid_sal = filtered_df[filtered_df['annual_salary'] > 0]
    q_low = valid_sal['annual_salary'].quantile(0.02)
    q_hi = valid_sal['annual_salary'].quantile(0.95)
    salary_df = valid_sal[(valid_sal['annual_salary'] >= q_low) & (valid_sal['annual_salary'] <= q_hi)]
    
    fig_salary = px.histogram(
        salary_df, x="annual_salary", color="cluster_label",
        marginal="violin", opacity=0.7, barmode="overlay", nbins=50,
        color_discrete_sequence=px.colors.qualitative.Set1,
        labels={'annual_salary': 'Standardized Annual Salary (USD)'}
    )
    fig_salary.update_layout(height=450, margin=dict(l=0, r=0, t=30, b=0), xaxis_tickformat='$,.0f')
    st.plotly_chart(fig_salary, use_container_width=True)

# --- QUADRANT 4: Geospatial Distribution ---
with col4:
    st.subheader("Geospatial / Work Arrangement Distribution")
    
    geo_counts = (
        filtered_df[filtered_df['location_plot'] != 'nan']['location_plot']
        .value_counts().head(12).reset_index()
    )
    geo_counts.columns = ['Location', 'Count']
    
    fig_geo = px.bar(
        geo_counts, x='Count', y='Location', orientation='h',
        color='Count', color_continuous_scale='Viridis'
    )
    fig_geo.update_layout(height=450, margin=dict(l=0, r=0, t=30, b=0), yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig_geo, use_container_width=True)

# ==========================================
# SKILL CLUSTER REFERENCE TABLE
# ==========================================
st.markdown("---")
st.subheader("Market Skill Definitions")
st.dataframe(skills_df[['Cluster Label', 'Top Skills']], use_container_width=True, hide_index=True)