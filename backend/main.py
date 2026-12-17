"""Customer Segmentation API (FastAPI).

Run locally from the project root:
    uvicorn backend.main:app --reload
Swagger UI: http://127.0.0.1:8000/docs
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "segmentation_pipeline.joblib"
bundle = joblib.load(MODEL_PATH)

pipeline = bundle["pipeline"]
pca = bundle["pca"]
FEATURES = bundle["features"]  # ["Age", "Income", "SpendingScore"]
SEGMENT_NAMES = bundle["segment_names"]

app = FastAPI(
    title="Customer Segmentation API",
    description="Assigns a customer to one of six segments using a K-Means pipeline "
                "(StandardScaler + KMeans) trained on Age, Annual Income and Spending Score.",
    version="1.0.0",
)


class CustomerIn(BaseModel):
    age: int = Field(..., ge=18, le=100, description="Customer age in years")
    income: float = Field(..., ge=0, le=500, description="Annual income in thousands of dollars (k$)")
    spending_score: int = Field(..., ge=1, le=100, description="Spending score from 1 to 100")

    model_config = ConfigDict(json_schema_extra={
        "example": {"age": 24, "income": 22, "spending_score": 85}
    })


class PCAPoint(BaseModel):
    pc1: float
    pc2: float


class PredictionOut(BaseModel):
    cluster: int
    segment: str
    description: str
    recommendation: str
    closeness_score: dict[str, float]
    pca: PCAPoint


@app.get("/")
def home():
    return {
        "message": "Customer Segmentation API is running",
        "docs": "/docs",
        "endpoints": ["/health", "/segments", "/predict"],
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, **bundle["metrics"]}


@app.get("/segments")
def segments():
    """All segments with their descriptions and recommendations."""
    return [
        {
            "cluster": int(c),
            "segment": name,
            "description": bundle["descriptions"][name],
            "recommendation": bundle["recommendations"][name],
        }
        for c, name in SEGMENT_NAMES.items()
    ]


@app.post("/predict", response_model=PredictionOut)
def predict(customer: CustomerIn):
    """Assign one customer to a segment."""
    row = pd.DataFrame(
        [[customer.age, customer.income, customer.spending_score]], columns=FEATURES
    )
    cluster = int(pipeline.predict(row)[0])
    segment = SEGMENT_NAMES[cluster]

    scaled = pipeline.named_steps["scaler"].transform(row)
    distances = pipeline.named_steps["kmeans"].transform(scaled)[0]  # distance to each centroid
    # K-Means gives a hard label, not a true probability. This score shows how close the
    # customer is to each segment centre (nearer = higher). All scores add up to 1.
    inverse = 1.0 / (distances + 1e-9)
    closeness = inverse / inverse.sum()
    closeness_score = {SEGMENT_NAMES[i]: round(float(closeness[i]), 3) for i in range(len(closeness))}
    closeness_score = dict(sorted(closeness_score.items(), key=lambda kv: kv[1], reverse=True))

    pc1, pc2 = pca.transform(scaled)[0]
    return PredictionOut(
        cluster=cluster,
        segment=segment,
        description=bundle["descriptions"][segment],
        recommendation=bundle["recommendations"][segment],
        closeness_score=closeness_score,
        pca=PCAPoint(pc1=round(float(pc1), 3), pc2=round(float(pc2), 3)),
    )
