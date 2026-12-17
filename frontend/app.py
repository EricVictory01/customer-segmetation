"""Customer Segmentation dashboard (Streamlit).

Run locally from the project root:
    streamlit run frontend/app.py
The "Predict a Customer" tab talks to the FastAPI backend. Set its address with the
API_URL secret (Streamlit Cloud) or the API_URL environment variable. Default: localhost.
"""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def get_api_url() -> str:
    try:
        url = st.secrets["API_URL"]
    except Exception:
        url = os.getenv("API_URL", "http://127.0.0.1:8000")
    return url.rstrip("/")


API_URL = get_api_url()

st.set_page_config(page_title="Customer Segmentation", page_icon="📊", layout="wide")


@st.cache_data
def load_reports():
    customers = pd.read_csv(REPORTS / "customers_segmented.csv")
    profiles = pd.read_csv(REPORTS / "segment_profiles.csv")
    summary = json.loads((REPORTS / "model_summary.json").read_text())
    return customers, profiles, summary


customers, profiles, summary = load_reports()
segment_order = profiles.sort_values("Avg_Spending", ascending=False)["Segment"].tolist()
palette = px.colors.qualitative.Safe
color_map = {seg: palette[i % len(palette)] for i, seg in enumerate(segment_order)}

# ---------------------------------------------------------------- header
st.title("📊 Customer Segmentation and Business Intelligence")
st.caption("K-Means clustering on Age, Annual Income and Spending Score (Mall Customers dataset).")

with st.sidebar:
    st.header("About")
    st.write(
        "This dashboard shows six customer segments found with unsupervised machine learning, "
        "and lets you place a new customer into one of them."
    )
    st.metric("Silhouette score", summary["silhouette"])
    st.metric("PCA variance (2 components)", f"{summary['pca_variance_2d'] * 100:.0f}%")
    st.divider()
    st.caption(f"API: {API_URL}")

tab_over, tab_map, tab_profile, tab_predict = st.tabs(
    ["Overview", "Segment Map", "Segment Profiles", "Predict a Customer"]
)

# ---------------------------------------------------------------- overview
with tab_over:
    top = profiles.sort_values("Avg_Spending", ascending=False).iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", summary["n_customers"])
    c2.metric("Segments", summary["n_clusters"])
    c3.metric("Highest-spending segment", top["Segment"])
    c4.metric("Average spending score", f"{customers['SpendingScore'].mean():.0f}")

    left, right = st.columns(2)
    with left:
        fig = px.pie(
            profiles, names="Segment", values="Customers", hole=0.45,
            color="Segment", color_discrete_map=color_map, title="Share of customers per segment",
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.scatter(
            customers, x="Income", y="SpendingScore", color="Segment", color_discrete_map=color_map,
            hover_data=["Age", "Gender"], title="Income vs Spending Score",
            labels={"Income": "Annual income (k$)", "SpendingScore": "Spending score"},
        )
        st.plotly_chart(fig, width="stretch")

    st.info(
        "**Key insight:** income alone does not predict spending. The *Cautious High Earners* earn "
        "as much as the *Premium Spenders* but spend far less. That gap is the biggest opportunity."
    )

# ---------------------------------------------------------------- map
with tab_map:
    chosen = st.multiselect("Show segments", segment_order, default=segment_order)
    view = customers[customers["Segment"].isin(chosen)]
    fig = px.scatter(
        view, x="PC1", y="PC2", color="Segment", color_discrete_map=color_map,
        hover_data=["Age", "Income", "SpendingScore", "Gender"],
        title="Customer segments in PCA space",
        labels={"PC1": "Principal component 1", "PC2": "Principal component 2"},
    )
    fig.update_traces(marker=dict(size=10, line=dict(width=0.5, color="white")))
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "PCA squeezes the three features into two so the groups can be drawn. "
        f"These two components keep {summary['pca_variance_2d'] * 100:.0f}% of the information."
    )

    fig3 = px.scatter_3d(
        view, x="Age", y="Income", z="SpendingScore", color="Segment", color_discrete_map=color_map,
        title="The same segments in the original three features",
    )
    st.plotly_chart(fig3, width="stretch")

# ---------------------------------------------------------------- profiles
with tab_profile:
    st.subheader("Segment profiles")
    table = profiles.set_index("Segment").loc[segment_order][
        ["Customers", "Share_%", "Avg_Age", "Avg_Income", "Avg_Spending", "Pct_Male"]
    ]
    st.dataframe(table, width="stretch")

    metric = st.radio(
        "Compare segments by", ["Avg_Spending", "Avg_Income", "Avg_Age"], horizontal=True,
    )
    fig = px.bar(
        profiles.set_index("Segment").loc[segment_order].reset_index(),
        x=metric, y="Segment", orientation="h", color="Segment", color_discrete_map=color_map,
        text=metric,
    )
    fig.update_layout(showlegend=False, yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Business recommendations")
    try:
        segs = requests.get(f"{API_URL}/segments", timeout=60).json()
        lookup = {s["segment"]: s for s in segs}
        for name in segment_order:
            s = lookup[name]
            with st.expander(f"{name}"):
                st.write(s["description"])
                st.success(s["recommendation"])
    except Exception:
        st.warning("Recommendations load from the API. Start the API, or wait a moment if it is waking up.")

# ---------------------------------------------------------------- predict
with tab_predict:
    st.subheader("Which segment does this customer belong to?")
    c1, c2, c3 = st.columns(3)
    age = c1.slider("Age", 18, 70, 30)
    income = c2.slider("Annual income (k$)", 0, 140, 60)
    score = c3.slider("Spending score (1-100)", 1, 100, 50)

    if st.button("Find segment", type="primary"):
        try:
            with st.spinner("Asking the API (the first call can take up to a minute if the server is asleep)..."):
                r = requests.post(
                    f"{API_URL}/predict",
                    json={"age": age, "income": income, "spending_score": score},
                    timeout=90,
                )
            r.raise_for_status()
            res = r.json()
        except Exception as e:
            st.error(f"Could not reach the API at {API_URL}. Details: {e}")
        else:
            st.success(f"Segment: **{res['segment']}**")
            st.write(res["description"])
            st.info(f"**Recommended action:** {res['recommendation']}")

            left, right = st.columns(2)
            with left:
                cs = pd.DataFrame(
                    {"Segment": list(res["closeness_score"]), "Closeness": list(res["closeness_score"].values())}
                )
                fig = px.bar(cs, x="Closeness", y="Segment", orientation="h",
                             color="Segment", color_discrete_map=color_map,
                             title="How close is this customer to each segment?")
                fig.update_layout(showlegend=False, yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig, width="stretch")
                st.caption("K-Means gives one hard label, not a true probability. "
                           "This score shows closeness to each segment centre. It adds up to 1.")
            with right:
                fig = px.scatter(customers, x="PC1", y="PC2", color="Segment",
                                 color_discrete_map=color_map, opacity=0.45,
                                 title="Where this customer lands")
                fig.add_scatter(x=[res["pca"]["pc1"]], y=[res["pca"]["pc2"]], mode="markers",
                                marker=dict(size=18, color="black", symbol="star"), name="New customer")
                st.plotly_chart(fig, width="stretch")
