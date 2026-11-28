from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator
import xgboost as xgb

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "credit_risk_model.pkl"))
THRESHOLD_PATH = Path(os.getenv("THRESHOLD_PATH", BASE_DIR / "best_threshold.pkl"))
STATIC_DIR = BASE_DIR / "static"

FEATURE_LABELS: dict[str, str] = {
    "person_age": "Age",
    "person_income": "Annual income",
    "person_home_ownership": "Home ownership",
    "person_emp_length": "Employment length",
    "loan_intent": "Loan purpose",
    "loan_grade": "Loan grade",
    "loan_amnt": "Loan amount",
    "loan_int_rate": "Interest rate",
    "loan_percent_income": "Loan-to-income ratio",
    "cb_person_default_on_file": "Prior default on file",
    "cb_person_cred_hist_length": "Credit history length",
}

NUMERIC_COLS = (
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
)

CATEGORICAL_COLS = (
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
)

ml_model: dict[str, Any] = {}


def _parse_cors_origins(raw: str) -> list[str]:
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["*"]


def _resolve_original_feature(transformed_name: str) -> str | None:
    if transformed_name.startswith("num__"):
        col = transformed_name[len("num__") :]
        return col if col in FEATURE_LABELS else None
    if transformed_name.startswith("cat__"):
        for col in CATEGORICAL_COLS:
            if transformed_name.startswith(f"cat__{col}_"):
                return col
    return None


def compute_shap_explanations(
    model: Any, input_df: pd.DataFrame, payload: dict[str, Any]
) -> tuple[float, list[dict[str, Any]]]:
    """Compute averaged TreeSHAP log-odds contributions across CV fold XGBoost pipelines."""
    calibrated = getattr(model, "calibrated_classifiers_", None)
    if not calibrated:
        return 0.0, []

    aggregated: dict[str, float] = {col: 0.0 for col in FEATURE_LABELS}
    base_value_sum = 0.0
    n_folds = len(calibrated)

    for fold in calibrated:
        pipeline = fold.estimator
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]

        transformed = preprocessor.transform(input_df)
        feature_names = preprocessor.get_feature_names_out()
        dmatrix = xgb.DMatrix(transformed)
        contribs = classifier.get_booster().predict(dmatrix, pred_contribs=True)[0]

        base_value_sum += float(contribs[-1])
        for name, value in zip(feature_names, contribs[:-1]):
            original = _resolve_original_feature(str(name))
            if original is not None:
                aggregated[original] += float(value)

    base_value = round(base_value_sum / n_folds, 4)
    explanations: list[dict[str, Any]] = []
    for col, label in FEATURE_LABELS.items():
        shap_val = round(aggregated[col] / n_folds, 4)
        if shap_val > 0:
            direction = "increases_risk"
        elif shap_val < 0:
            direction = "decreases_risk"
        else:
            direction = "neutral"

        explanations.append(
            {
                "feature": col,
                "label": label,
                "value": payload[col],
                "shap_value": shap_val,
                "direction": direction,
            }
        )

    explanations.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
    return base_value, explanations


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_model["model"] = joblib.load(MODEL_PATH)
    ml_model["threshold"] = float(joblib.load(THRESHOLD_PATH))
    yield
    ml_model.clear()


app = FastAPI(
    title="Credit Ledger — Explainable Credit Risk Assessment API",
    version="1.1.0",
    lifespan=lifespan,
)

cors_origins = _parse_cors_origins(os.getenv("CORS_ORIGINS", "*"))
allow_all = "*" in cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if allow_all else cors_origins,
    allow_credentials=not allow_all,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LoanApplication(BaseModel):
    person_age: int = Field(..., ge=18, le=100, description="Applicant age in years")
    person_income: float = Field(..., gt=0, description="Applicant annual income")
    person_home_ownership: Literal["RENT", "MORTGAGE", "OWN", "OTHER"]
    person_emp_length: float = Field(
        ..., ge=0, le=60, description="Employment length in years"
    )
    loan_intent: Literal[
        "PERSONAL",
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION",
    ]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(..., gt=0, description="Requested loan amount")
    loan_int_rate: float = Field(..., ge=0, le=40, description="Interest rate (%)")
    loan_percent_income: float = Field(
        ..., ge=0, le=1, description="Loan amount divided by annual income"
    )
    cb_person_default_on_file: Literal["Y", "N"]
    cb_person_cred_hist_length: int = Field(
        ..., ge=0, le=60, description="Credit history length in years"
    )

    @model_validator(mode="after")
    def validate_employment_vs_age(self) -> "LoanApplication":
        if self.person_emp_length > self.person_age:
            raise ValueError("person_emp_length cannot exceed person_age")
        return self


@app.get("/health")
def health():
    model_loaded = "model" in ml_model and "threshold" in ml_model
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model artifacts not loaded")
    return {
        "status": "ok",
        "model_loaded": True,
        "threshold": ml_model["threshold"],
    }


@app.post("/predict")
def predict(data: LoanApplication):
    if "model" not in ml_model or "threshold" not in ml_model:
        raise HTTPException(status_code=503, detail="Model artifacts not loaded")

    payload = data.model_dump()
    input_df = pd.DataFrame([payload])

    probability = float(ml_model["model"].predict_proba(input_df)[:, 1][0])
    threshold = float(ml_model["threshold"])
    prediction = int(probability >= threshold)
    base_value, shap_explanations = compute_shap_explanations(
        ml_model["model"], input_df, payload
    )

    return {
        "default_probability": probability,
        "default_prediction": prediction,
        "threshold": threshold,
        "Result": "High Risk" if prediction == 1 else "Low Risk",
        "base_value": base_value,
        "shap_explanations": shap_explanations,
    }


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
