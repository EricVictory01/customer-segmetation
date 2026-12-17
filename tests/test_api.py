"""Run from the project root:  pytest -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_segments_returns_six():
    r = client.get("/segments")
    assert r.status_code == 200
    assert len(r.json()) == 6


def test_predict_known_profiles():
    cases = [
        ({"age": 24, "income": 22, "spending_score": 85}, "Young Trendsetters"),
        ({"age": 35, "income": 95, "spending_score": 88}, "Premium Spenders"),
        ({"age": 45, "income": 100, "spending_score": 12}, "Cautious High Earners"),
    ]
    for payload, expected in cases:
        r = client.post("/predict", json=payload)
        assert r.status_code == 200
        body = r.json()
        assert body["segment"] == expected
        assert abs(sum(body["closeness_score"].values()) - 1) < 0.01


def test_predict_rejects_bad_input():
    r = client.post("/predict", json={"age": 5, "income": 22, "spending_score": 85})
    assert r.status_code == 422
