
from pathlib import Path
from typing import Optional

import json
import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict


# ============================================================
# CHEMINS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"


# ============================================================
# CHARGEMENT DU MODÈLE
# ============================================================

MODEL_PATH = ARTIFACTS / "final_model.joblib"
THRESHOLD_PATH = ARTIFACTS / "threshold.json"
METADATA_PATH = ARTIFACTS / "model_metadata.json"


model = joblib.load(MODEL_PATH)

with open(THRESHOLD_PATH, encoding="utf-8") as f:
    threshold = float(json.load(f)["threshold"])

with open(METADATA_PATH, encoding="utf-8") as f:
    metadata = json.load(f)


# ============================================================
# APPLICATION
# ============================================================

app = FastAPI(
    title="Telco Customer Churn API",
    version="1.0.0",
    description="API de prédiction du risque de churn."
)


# ============================================================
# SCHEMA D'ENTRÉE
# ============================================================

class CustomerInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str

    tenure: int

    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str

    Contract: str
    PaperlessBilling: str
    PaymentMethod: str

    MonthlyCharges: float

    # Permet de tester la gestion des valeurs manquantes
    TotalCharges: Optional[float] = None


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def add_features_m3(X):

    X = X.copy()

    X["charges_per_tenure"] = (
        X["TotalCharges"] /
        X["tenure"].replace(0, np.nan)
    )

    return X


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "version": app.version,
        "model_loaded": model is not None
    }


# ============================================================
# MODEL INFO
# ============================================================

@app.get("/model-info")
def model_info():

    return {
        "model_name": metadata.get(
            "model_name",
            "unknown"
        ),

        "calibration": metadata.get(
            "calibration",
            "unknown"
        ),

        "threshold": threshold,

        "features_engineering": metadata.get(
            "features_engineering",
            []
        ),

        "performance": {
            "test_recall": metadata.get(
                "test_recall"
            ),

            "test_f1": metadata.get(
                "test_f1"
            ),

            "test_roc_auc": metadata.get(
                "test_roc_auc"
            ),

            "test_brier_score": metadata.get(
                "test_brier_score"
            ),

            "optuna_best_cv_recall": metadata.get(
                "optuna_best_cv_recall"
            )
        },

        "optuna_trials": metadata.get(
            "optuna_trials"
        )
    }


# ============================================================
# PREDICTION
# ============================================================

@app.post("/predict")
def predict(customer: CustomerInput):

    try:

        # Conversion JSON -> DataFrame
        X = pd.DataFrame(
            [customer.model_dump()]
        )

        # Conversion explicite
        X["TotalCharges"] = pd.to_numeric(
            X["TotalCharges"],
            errors="coerce"
        )

        # Feature engineering identique à M3/M4
        X = add_features_m3(X)

        # Probabilité de churn
        probability = float(
            model.predict_proba(X)[:, 1][0]
        )

        # Seuil métier M4
        prediction = int(
            probability >= threshold
        )

        return {
            "churn_probability": probability,
            "prediction": prediction,
            "churn": "Yes" if prediction == 1 else "No",
            "threshold": threshold
        }

    except Exception as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )
