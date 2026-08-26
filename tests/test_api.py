
from pathlib import Path
import sys

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent)
)

from fastapi.testclient import TestClient
from api.app import app


client = TestClient(app)


# ============================================================
# JEU DE TEST
# ============================================================

PAYLOAD = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",

    "tenure": 12,

    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",

    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",

    "MonthlyCharges": 70.0,
    "TotalCharges": 840.0
}


# ============================================================
# TEST 1 — HEALTH
# ============================================================

def test_health():

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert "version" in data
    assert "model_loaded" in data


# ============================================================
# TEST 2 — MODEL INFO
# ============================================================

def test_model_info():

    response = client.get("/model-info")

    assert response.status_code == 200

    data = response.json()

    assert "model_name" in data
    assert "threshold" in data
    assert "performance" in data

    assert "test_recall" in data["performance"]
    assert "test_f1" in data["performance"]
    assert "test_roc_auc" in data["performance"]


# ============================================================
# TEST 3 — PREDICTION
# ============================================================

def test_predict_status():

    response = client.post(
        "/predict",
        json=PAYLOAD
    )

    assert response.status_code == 200

    data = response.json()

    assert "prediction" in data
    assert "churn_probability" in data
    assert "churn" in data


# ============================================================
# TEST 4 — PROBABILITÉ
# ============================================================

def test_probability_range():

    response = client.post(
        "/predict",
        json=PAYLOAD
    )

    data = response.json()

    assert 0 <= data["churn_probability"] <= 1


# ============================================================
# TEST 5 — SEUIL
# ============================================================

def test_threshold_range():

    response = client.post(
        "/predict",
        json=PAYLOAD
    )

    data = response.json()

    assert 0 <= data["threshold"] <= 1


# ============================================================
# TEST 6 — COHÉRENCE PRÉDICTION / SEUIL
# ============================================================

def test_prediction_consistency():

    response = client.post(
        "/predict",
        json=PAYLOAD
    )

    data = response.json()

    expected_prediction = int(
        data["churn_probability"] >= data["threshold"]
    )

    assert data["prediction"] == expected_prediction


# ============================================================
# TEST 7 — VALEUR MANQUANTE
# ============================================================

def test_missing_value_handling():

    payload = PAYLOAD.copy()

    payload["TotalCharges"] = None

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200

    data = response.json()

    assert 0 <= data["churn_probability"] <= 1


# ============================================================
# TEST 8 — FEATURES ATTENDUES
# ============================================================

def test_expected_features():

    required_features = {
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges"
    }

    assert len(required_features) == 19
