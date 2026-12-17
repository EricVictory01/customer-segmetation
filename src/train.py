"""Train the customer segmentation pipeline and save everything the API and dashboard need.

Run from the project root:
    python src/train.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Mall_Customers.csv"
MODEL_PATH = ROOT / "model" / "segmentation_pipeline.joblib"
REPORTS = ROOT / "reports"

FEATURES = ["Age", "Income", "SpendingScore"]
N_CLUSTERS = 6
RANDOM_STATE = 42

DESCRIPTIONS = {
    "Premium Spenders": "High income and high spending. Your most valuable customers.",
    "Cautious High Earners": "High income but very low spending. They can afford more but are not buying.",
    "Young Trendsetters": "Low income, high spending, and young. Enthusiastic and trend-driven.",
    "Budget Conscious": "Low income and low spending. Price-sensitive shoppers.",
    "Young Moderates": "Mid income, average spending, and young. A growth group.",
    "Mature Moderates": "Mid income, average spending, and older. A stable, reliable base.",
}

RECOMMENDATIONS = {
    "Premium Spenders": "Run VIP and loyalty programmes, give early access to new collections and offer premium service. Protect this group first.",
    "Cautious High Earners": "Biggest untapped opportunity. Test quality-led offers and personal recommendations, and find out what is missing for them.",
    "Young Trendsetters": "Use social media, influencer campaigns, instalment payments and student deals. Watch for churn when budgets get tight.",
    "Budget Conscious": "Use discount bundles and clearance promotions. Low priority for premium campaigns.",
    "Young Moderates": "Encourage upgrades with loyalty points, trend-led promotions and digital engagement.",
    "Mature Moderates": "Focus on comfort, quality, convenience and in-store experience. Retention matters more than acquisition.",
}


def load_data() -> pd.DataFrame:
    """Step 1: load the data and give the columns clean names."""
    df = pd.read_csv(DATA_PATH)
    return df.rename(columns={
        "Annual Income (k$)": "Income",
        "Spending Score (1-100)": "SpendingScore",
    })


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Step 2: remove duplicates and missing rows (this dataset has none, but the check stays)."""
    return df.drop_duplicates().dropna(subset=FEATURES).reset_index(drop=True)


def name_segment(row: pd.Series) -> str:
    """Name a cluster from its average Age, Income and Spending Score."""
    hi_inc, lo_inc = row["Avg_Income"] >= 70, row["Avg_Income"] <= 40
    hi_sp, lo_sp = row["Avg_Spending"] >= 65, row["Avg_Spending"] <= 35
    if hi_inc and hi_sp:
        return "Premium Spenders"
    if hi_inc and lo_sp:
        return "Cautious High Earners"
    if lo_inc and hi_sp:
        return "Young Trendsetters"
    if lo_inc and lo_sp:
        return "Budget Conscious"
    return "Mature Moderates" if row["Avg_Age"] >= 40 else "Young Moderates"


def main() -> None:
    df = clean_data(load_data())
    X = df[FEATURES]

    # Step 3: scaling + K-Means inside one Pipeline, so new customers get the same treatment
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=N_CLUSTERS, init="k-means++", n_init=10, random_state=RANDOM_STATE)),
    ])
    df["Cluster"] = pipeline.fit_predict(X)
    X_scaled = pipeline.named_steps["scaler"].transform(X)

    # Step 4: PCA for the 2D segment map
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_scaled)
    df[["PC1", "PC2"]] = pca.transform(X_scaled)

    # Step 5: profile and name every segment
    profile = df.groupby("Cluster").agg(
        Customers=("CustomerID", "count"),
        Avg_Age=("Age", "mean"),
        Avg_Income=("Income", "mean"),
        Avg_Spending=("SpendingScore", "mean"),
        Pct_Male=("Gender", lambda s: (s == "Male").mean() * 100),
    ).round(1)
    profile["Share_%"] = (profile["Customers"] / len(df) * 100).round(1)
    profile["Segment"] = profile.apply(name_segment, axis=1)
    assert profile["Segment"].is_unique, "Two clusters got the same name. Adjust name_segment()."
    segment_names = profile["Segment"].to_dict()
    df["Segment"] = df["Cluster"].map(segment_names)

    metrics = {
        "n_customers": int(len(df)),
        "n_clusters": N_CLUSTERS,
        "silhouette": round(float(silhouette_score(X_scaled, df["Cluster"])), 3),
        "inertia": round(float(pipeline.named_steps["kmeans"].inertia_), 1),
        "pca_variance_2d": round(float(pca.explained_variance_ratio_.sum()), 3),
        "features": FEATURES,
    }

    # Step 6: save the model bundle and the report files
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({
        "pipeline": pipeline,
        "pca": pca,
        "features": FEATURES,
        "segment_names": segment_names,
        "descriptions": DESCRIPTIONS,
        "recommendations": RECOMMENDATIONS,
        "metrics": metrics,
    }, MODEL_PATH)

    REPORTS.mkdir(exist_ok=True)
    df.to_csv(REPORTS / "customers_segmented.csv", index=False)
    profile.reset_index().to_csv(REPORTS / "segment_profiles.csv", index=False)
    (REPORTS / "model_summary.json").write_text(json.dumps(metrics, indent=2))

    print("Model saved:", MODEL_PATH.relative_to(ROOT))
    print(json.dumps(metrics, indent=2))
    print(profile[["Segment", "Customers", "Avg_Age", "Avg_Income", "Avg_Spending"]].to_string())


if __name__ == "__main__":
    main()
