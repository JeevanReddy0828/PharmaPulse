"""
PharmaPulse Streamlit Dashboard
===============================
Interactive dashboard for drug review analytics.

Features:
- Social Listening: Topic trends, sentiment analysis
- Hypothesis Testing: Statistical comparisons
- Drug Recommendations
- Semantic Search
"""

import os
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page config
st.set_page_config(
    page_title="PharmaPulse Analytics",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        margin-bottom: 2rem;
    }
    /* Fix metric label visibility */
    [data-testid="stMetricLabel"] {
        font-size: 1rem !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 2rem !important;
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_data():
    """Load processed data."""
    data_paths = [
        Path("data/silver/reviews_nlp.parquet"),
        Path("data/silver/reviews.parquet"),
    ]
    
    for path in data_paths:
        if path.exists():
            return pd.read_parquet(path)
    
    # Generate sample data if none exists
    st.warning("No data found. Generating sample data...")
    return generate_sample_data()


@st.cache_data
def load_gold_tables():
    """Load gold analytics tables."""
    tables = {}
    gold_dir = Path("data/gold")
    
    for name in ["drug_summary", "condition_summary", "drug_condition_matrix", "hypothesis_tests"]:
        path = gold_dir / f"{name}.parquet"
        if path.exists():
            tables[name] = pd.read_parquet(path)
    
    return tables


def generate_sample_data():
    """Generate sample data for demo."""
    np.random.seed(42)
    n = 1000
    
    drugs = ["Lexapro", "Zoloft", "Prozac", "Xanax", "Adderall", "Vyvanse", "Ambien", "Gabapentin"]
    conditions = ["Depression", "Anxiety", "ADHD", "Insomnia", "Chronic Pain"]
    
    data = {
        "drug_name_normalized": np.random.choice(drugs, n),
        "condition_normalized": np.random.choice(conditions, n),
        "rating": np.random.choice(range(1, 11), n, p=[0.05, 0.03, 0.05, 0.07, 0.08, 0.10, 0.12, 0.15, 0.17, 0.18]),
        "review_text": ["Sample review text..."] * n,
        "overall_sentiment": np.random.uniform(-1, 1, n),
        "has_side_effects": np.random.choice([True, False], n, p=[0.4, 0.6]),
        "side_effect_count": np.random.choice([0, 1, 2, 3], n, p=[0.5, 0.3, 0.15, 0.05]),
        "topic_id": np.random.choice(range(10), n),
        "word_count": np.random.randint(20, 500, n),
    }
    
    df = pd.DataFrame(data)
    df["high_satisfaction"] = (df["rating"] >= 7).astype(int)
    
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

def render_sidebar(df):
    """Render sidebar filters."""
    st.sidebar.image("https://via.placeholder.com/150x50?text=PharmaPulse", width=150)
    st.sidebar.title("🎛️ Filters")
    
    # Drug filter
    drug_col = "drug_name_normalized" if "drug_name_normalized" in df.columns else "drug_name"
    drugs = ["All"] + sorted(df[drug_col].dropna().unique().tolist())
    selected_drug = st.sidebar.selectbox("Drug", drugs)
    
    # Condition filter
    cond_col = "condition_normalized" if "condition_normalized" in df.columns else "condition"
    conditions = ["All"] + sorted(df[cond_col].dropna().unique().tolist())
    selected_condition = st.sidebar.selectbox("Condition", conditions)
    
    # Rating filter
    rating_range = st.sidebar.slider("Rating Range", 1, 10, (1, 10))
    
    # Apply filters
    mask = pd.Series([True] * len(df))
    
    if selected_drug != "All":
        mask &= df[drug_col] == selected_drug
    
    if selected_condition != "All":
        mask &= df[cond_col] == selected_condition
    
    mask &= df["rating"].between(rating_range[0], rating_range[1])
    
    return df[mask], selected_drug, selected_condition


# ═══════════════════════════════════════════════════════════════════════════════
# OVERVIEW PAGE
# ═══════════════════════════════════════════════════════════════════════════════

def render_overview(df, filtered_df):
    """Render overview dashboard."""
    st.markdown('<h1 class="main-header">💊 PharmaPulse Analytics</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Social Listening + Drug Experience Analytics</p>', unsafe_allow_html=True)
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Reviews", f"{len(filtered_df):,}")
    
    with col2:
        st.metric("Avg Rating", f"{filtered_df['rating'].mean():.1f}/10")
    
    with col3:
        if "high_satisfaction" in filtered_df.columns:
            sat_rate = filtered_df["high_satisfaction"].mean() * 100
            st.metric("Satisfaction Rate", f"{sat_rate:.1f}%")
        else:
            st.metric("High Ratings", f"{(filtered_df['rating'] >= 7).mean()*100:.1f}%")
    
    with col4:
        if "has_side_effects" in filtered_df.columns:
            se_rate = filtered_df["has_side_effects"].mean() * 100
            st.metric("Side Effect Mentions", f"{se_rate:.1f}%")
        else:
            drug_col = "drug_name_normalized" if "drug_name_normalized" in filtered_df.columns else "drug_name"
            st.metric("Unique Drugs", f"{filtered_df[drug_col].nunique()}")
    
    st.markdown("---")
    
    # Charts row
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Rating Distribution")
        fig = px.histogram(
            filtered_df, x="rating", nbins=10,
            color_discrete_sequence=["#667eea"],
            labels={"rating": "Rating", "count": "Count"}
        )
        fig.update_layout(bargap=0.1, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("💊 Top Drugs by Review Count")
        drug_col = "drug_name_normalized" if "drug_name_normalized" in filtered_df.columns else "drug_name"
        drug_counts = filtered_df[drug_col].value_counts().head(10)
        fig = px.bar(
            x=drug_counts.values, y=drug_counts.index,
            orientation='h',
            color_discrete_sequence=["#764ba2"],
            labels={"x": "Reviews", "y": "Drug"}
        )
        fig.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
    
    # Second row
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏥 Conditions Overview")
        cond_col = "condition_normalized" if "condition_normalized" in filtered_df.columns else "condition"
        cond_stats = filtered_df.groupby(cond_col).agg({
            "rating": ["count", "mean"]
        }).round(2)
        cond_stats.columns = ["Reviews", "Avg Rating"]
        cond_stats = cond_stats.sort_values("Reviews", ascending=False).head(10)
        st.dataframe(cond_stats, use_container_width=True)
    
    with col2:
        st.subheader("😊 Sentiment Distribution")
        if "overall_sentiment" in filtered_df.columns:
            fig = px.histogram(
                filtered_df, x="overall_sentiment", nbins=30,
                color_discrete_sequence=["#48bb78"],
                labels={"overall_sentiment": "Sentiment Score"}
            )
            fig.add_vline(x=0, line_dash="dash", line_color="red")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Run NLP pipeline to see sentiment analysis")


# ═══════════════════════════════════════════════════════════════════════════════
# SOCIAL LISTENING PAGE
# ═══════════════════════════════════════════════════════════════════════════════

def render_social_listening(df, filtered_df):
    """Render social listening analytics."""
    st.header("📢 Social Listening Analytics")
    
    tab1, tab2, tab3 = st.tabs(["Topic Analysis", "Side Effects", "Sentiment Trends"])
    
    with tab1:
        st.subheader("Topic Distribution")
        
        if "topic_id" in filtered_df.columns:
            topic_counts = filtered_df["topic_id"].value_counts().head(15)
            
            fig = px.bar(
                x=topic_counts.index.astype(str),
                y=topic_counts.values,
                color=topic_counts.values,
                color_continuous_scale="Viridis",
                labels={"x": "Topic ID", "y": "Count"}
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Topic-rating correlation
            topic_ratings = filtered_df.groupby("topic_id")["rating"].mean().sort_values()
            
            st.subheader("Topic Satisfaction")
            fig2 = px.bar(
                x=topic_ratings.index.astype(str),
                y=topic_ratings.values,
                color=topic_ratings.values,
                color_continuous_scale="RdYlGn",
                labels={"x": "Topic", "y": "Avg Rating"}
            )
            fig2.add_hline(y=filtered_df["rating"].mean(), line_dash="dash", line_color="gray")
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Run NLP pipeline to see topic analysis")
    
    with tab2:
        st.subheader("Side Effect Analysis")
        
        if "side_effect_count" in filtered_df.columns:
            col1, col2 = st.columns(2)
            
            with col1:
                se_counts = filtered_df["side_effect_count"].value_counts().sort_index()
                fig = px.pie(
                    values=se_counts.values,
                    names=[f"{i} effects" for i in se_counts.index],
                    title="Side Effects per Review",
                    color_discrete_sequence=px.colors.sequential.RdBu
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Rating by side effect presence
                if "has_side_effects" in filtered_df.columns:
                    se_rating = filtered_df.groupby("has_side_effects")["rating"].mean()
                    
                    fig = px.bar(
                        x=["No Side Effects", "Has Side Effects"],
                        y=se_rating.values,
                        color=["green", "red"],
                        title="Avg Rating by Side Effect Presence"
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # Side effect categories
            se_cols = [c for c in filtered_df.columns if c.startswith("has_") and c != "has_side_effects"]
            if se_cols:
                st.subheader("Side Effect Categories")
                se_rates = {col.replace("has_", ""): filtered_df[col].mean() * 100 for col in se_cols}
                se_df = pd.DataFrame({"Category": se_rates.keys(), "Rate (%)": se_rates.values()})
                se_df = se_df.sort_values("Rate (%)", ascending=False)
                
                fig = px.bar(se_df, x="Category", y="Rate (%)", color="Rate (%)",
                            color_continuous_scale="Reds")
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Run NLP pipeline to see side effect analysis")
    
    with tab3:
        st.subheader("Sentiment Analysis")
        
        if "overall_sentiment" in filtered_df.columns:
            drug_col = "drug_name_normalized" if "drug_name_normalized" in filtered_df.columns else "drug_name"
            
            # Sentiment by drug
            drug_sentiment = filtered_df.groupby(drug_col).agg({
                "overall_sentiment": "mean",
                "rating": ["mean", "count"]
            }).round(3)
            drug_sentiment.columns = ["Avg Sentiment", "Avg Rating", "Reviews"]
            drug_sentiment = drug_sentiment[drug_sentiment["Reviews"] >= 10].sort_values("Avg Sentiment", ascending=False)
            
            fig = px.scatter(
                drug_sentiment.reset_index(),
                x="Avg Sentiment",
                y="Avg Rating",
                size="Reviews",
                color="Avg Sentiment",
                hover_name=drug_col,
                color_continuous_scale="RdYlGn",
                title="Drug Sentiment vs Rating"
            )
            fig.add_vline(x=0, line_dash="dash", line_color="gray")
            fig.add_hline(y=5.5, line_dash="dash", line_color="gray")
            st.plotly_chart(fig, use_container_width=True)
            
            st.dataframe(drug_sentiment.head(20), use_container_width=True)
        else:
            st.info("Run NLP pipeline to see sentiment trends")


# ═══════════════════════════════════════════════════════════════════════════════
# HYPOTHESIS TESTING PAGE
# ═══════════════════════════════════════════════════════════════════════════════

def render_hypothesis_testing(df, filtered_df, gold_tables):
    """Render hypothesis testing results."""
    st.header("🔬 Hypothesis Testing")
    
    if "hypothesis_tests" in gold_tables:
        tests_df = gold_tables["hypothesis_tests"]
        
        st.subheader("Statistical Test Results")
        
        # Highlight significant results
        def highlight_significant(row):
            if row["reject_null"]:
                return ["background-color: #c6f6d5"] * len(row)
            return [""] * len(row)
        
        display_cols = ["test_name", "p_value", "effect_size", "effect_size_interpretation", "reject_null"]
        available_cols = [c for c in display_cols if c in tests_df.columns]
        
        st.dataframe(
            tests_df[available_cols].style.apply(highlight_significant, axis=1),
            use_container_width=True
        )
        
        # Visualization
        if "effect_size" in tests_df.columns:
            fig = px.bar(
                tests_df,
                x="test_name",
                y="effect_size",
                color="reject_null",
                color_discrete_map={True: "#48bb78", False: "#fc8181"},
                title="Effect Sizes by Test"
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
    
    else:
        st.info("Run hypothesis tests to see results: `python -m src.stats.hypothesis_tests`")
    
    # Interactive comparison tool
    st.markdown("---")
    st.subheader("🔍 Interactive Drug Comparison")
    
    drug_col = "drug_name_normalized" if "drug_name_normalized" in filtered_df.columns else "drug_name"
    drugs = sorted(filtered_df[drug_col].dropna().unique())
    
    col1, col2 = st.columns(2)
    
    with col1:
        drug1 = st.selectbox("Drug A", drugs, index=0)
    
    with col2:
        drug2 = st.selectbox("Drug B", drugs, index=min(1, len(drugs)-1))
    
    if drug1 != drug2:
        ratings1 = filtered_df[filtered_df[drug_col] == drug1]["rating"]
        ratings2 = filtered_df[filtered_df[drug_col] == drug2]["rating"]
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(f"{drug1} Mean", f"{ratings1.mean():.2f}", f"n={len(ratings1)}")
        
        with col2:
            st.metric(f"{drug2} Mean", f"{ratings2.mean():.2f}", f"n={len(ratings2)}")
        
        with col3:
            diff = ratings1.mean() - ratings2.mean()
            st.metric("Difference", f"{diff:+.2f}")
        
        # Distribution comparison
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=ratings1, name=drug1, opacity=0.7))
        fig.add_trace(go.Histogram(x=ratings2, name=drug2, opacity=0.7))
        fig.update_layout(barmode="overlay", title="Rating Distribution Comparison")
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# RECOMMENDER PAGE
# ═══════════════════════════════════════════════════════════════════════════════

def render_recommender(df, filtered_df):
    """Render drug recommender interface."""
    st.header("💡 Drug Recommendations")
    
    cond_col = "condition_normalized" if "condition_normalized" in df.columns else "condition"
    conditions = sorted(df[cond_col].dropna().unique())
    
    selected_condition = st.selectbox("Select Condition", conditions)
    
    exclude_drugs = st.multiselect(
        "Exclude Drugs (already tried)",
        sorted(df["drug_name_normalized" if "drug_name_normalized" in df.columns else "drug_name"].dropna().unique())
    )
    
    n_recs = st.slider("Number of Recommendations", 3, 20, 10)
    
    if st.button("Get Recommendations", type="primary"):
        # Simple popularity-based recommendations
        drug_col = "drug_name_normalized" if "drug_name_normalized" in df.columns else "drug_name"
        
        cond_df = df[df[cond_col].str.lower() == selected_condition.lower()]
        
        if exclude_drugs:
            cond_df = cond_df[~cond_df[drug_col].isin(exclude_drugs)]
        
        recs = cond_df.groupby(drug_col).agg({
            "rating": ["mean", "count", "std"]
        }).round(2)
        recs.columns = ["Avg Rating", "Reviews", "Rating Std"]
        recs = recs[recs["Reviews"] >= 5]
        recs["Score"] = (recs["Avg Rating"] * 0.7 + (recs["Reviews"] / recs["Reviews"].max()) * 3).round(2)
        recs = recs.sort_values("Score", ascending=False).head(n_recs)
        
        st.subheader(f"Top {n_recs} Recommendations for {selected_condition}")
        
        for i, (drug, row) in enumerate(recs.iterrows(), 1):
            with st.expander(f"{i}. {drug} - Score: {row['Score']:.1f}"):
                col1, col2, col3 = st.columns(3)
                col1.metric("Avg Rating", f"{row['Avg Rating']:.1f}/10")
                col2.metric("Reviews", f"{int(row['Reviews'])}")
                col3.metric("Consistency", f"±{row['Rating Std']:.1f}")


# ═══════════════════════════════════════════════════════════════════════════════
# SEARCH PAGE
# ═══════════════════════════════════════════════════════════════════════════════

def render_search(df, filtered_df):
    """Render semantic search interface."""
    st.header("🔎 Review Search")
    
    query = st.text_input("Search reviews", placeholder="e.g., 'weight gain side effects'")
    
    col1, col2 = st.columns(2)
    with col1:
        drug_filter = st.selectbox("Filter by Drug", ["All"] + sorted(
            df["drug_name_normalized" if "drug_name_normalized" in df.columns else "drug_name"].dropna().unique().tolist()
        ))
    with col2:
        n_results = st.slider("Results", 5, 50, 10)
    
    if query:
        # Simple keyword search (replace with FAISS in production)
        mask = df["review_text"].str.lower().str.contains(query.lower(), na=False)
        
        if drug_filter != "All":
            drug_col = "drug_name_normalized" if "drug_name_normalized" in df.columns else "drug_name"
            mask &= df[drug_col] == drug_filter
        
        results = df[mask].head(n_results)
        
        st.write(f"Found {mask.sum()} matching reviews")
        
        for i, row in results.iterrows():
            drug = row.get("drug_name_normalized", row.get("drug_name", "Unknown"))
            rating = row.get("rating", "N/A")
            text = row.get("review_text", "")[:400]
            
            with st.expander(f"[{drug}] Rating: {rating}/10"):
                st.write(text + "...")
                
                if "overall_sentiment" in row:
                    sentiment = row["overall_sentiment"]
                    color = "green" if sentiment > 0 else "red"
                    st.markdown(f"Sentiment: :{color}[{sentiment:.2f}]")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    # Load data
    df = load_data()
    gold_tables = load_gold_tables()
    
    # Sidebar filters
    filtered_df, selected_drug, selected_condition = render_sidebar(df)
    
    # Navigation
    st.sidebar.markdown("---")
    st.sidebar.title("📍 Navigation")
    
    page = st.sidebar.radio(
        "Go to",
        ["Overview", "Social Listening", "Hypothesis Testing", "Recommendations", "Search"]
    )
    
    # Render selected page
    if page == "Overview":
        render_overview(df, filtered_df)
    elif page == "Social Listening":
        render_social_listening(df, filtered_df)
    elif page == "Hypothesis Testing":
        render_hypothesis_testing(df, filtered_df, gold_tables)
    elif page == "Recommendations":
        render_recommender(df, filtered_df)
    elif page == "Search":
        render_search(df, filtered_df)
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("**PharmaPulse** v1.0")


if __name__ == "__main__":
    main()