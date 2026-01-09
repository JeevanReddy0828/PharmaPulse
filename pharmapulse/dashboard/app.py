from __future__ import annotations
import streamlit as st
import pandas as pd
from pharmapulse.config import PATHS
from pharmapulse.retrieval.search import search as search_reviews
from pharmapulse.models.recommender import recommend_for_condition
from pharmapulse.stats.run_hypotheses import top_pairwise_tests_for_condition

st.set_page_config(page_title="PharmaPulse", layout="wide")

st.title("PharmaPulse — Social Listening + Drug Analytics (ZS-style)")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Retrieval Search", "Recommender", "Hypothesis Tests"])

with tab1:
    st.subheader("Top conditions & ratings")
    p = PATHS.data_gold / "by_condition.parquet"
    if p.exists():
        df = pd.read_parquet(p).head(25)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("Run pipeline first: `python -m pharmapulse.run_pipeline --all`")

with tab2:
    st.subheader("Search reviews (TF‑IDF similarity)")
    q = st.text_input("Query", "nausea and insomnia")
    k = st.slider("Results", 5, 25, 10)
    if st.button("Search"):
        try:
            res = search_reviews(q, k=k)
            st.dataframe(res, use_container_width=True)
        except Exception as e:
            st.error(str(e))

with tab3:
    st.subheader("Condition-aware drug recommendations")
    condition = st.text_input("Condition", "Depression")
    top_k = st.slider("Top K", 5, 20, 10)
    min_n = st.slider("Min reviews per drug", 10, 200, 50)
    if st.button("Recommend"):
        try:
            rec = recommend_for_condition(condition, top_k=top_k, min_reviews=min_n)
            if rec.empty:
                st.warning("No results. Try a condition that exists in the dataset.")
            else:
                st.dataframe(rec, use_container_width=True)
        except Exception as e:
            st.error(str(e))

with tab4:
    st.subheader("Pairwise drug rating hypothesis tests (BH corrected)")
    condition = st.text_input("Condition for tests", "Depression", key="cond_tests")
    top_n = st.slider("Top N drugs", 4, 10, 6)
    min_n = st.slider("Min reviews per drug (tests)", 20, 200, 50, key="min_n_tests")
    if st.button("Run tests"):
        try:
            out = top_pairwise_tests_for_condition(condition, top_n_drugs=top_n, min_n=min_n)
            if out.empty:
                st.warning("No tests run. Increase top N or lower min reviews.")
            else:
                st.dataframe(out, use_container_width=True)
        except Exception as e:
            st.error(str(e))
