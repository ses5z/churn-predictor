"""Load the saved model and score customers."""

import json

import joblib
import pandas as pd

from src.data import ROOT, clean
from src.features import FEATURES

MODEL_PATH = ROOT / "models" / "churn_model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"

# Raw (unscored) CSV files must have these columns.
REQUIRED_COLUMNS = FEATURES


class InvalidInputError(ValueError):
    """Raised when an uploaded file does not look like Telco customer data."""


def load_model():
    return joblib.load(MODEL_PATH)


def default_threshold() -> float:
    return json.loads(METRICS_PATH.read_text())["test"]["threshold"]


def validate(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise InvalidInputError(f"Missing required columns: {', '.join(missing)}")


def risk_level(p: float) -> str:
    """Simple, explainable buckets."""
    return "High" if p >= 0.6 else "Medium" if p >= 0.3 else "Low"


def predict_proba(df: pd.DataFrame, model=None):
    """Churn probability (0-1) for every row of a raw customer DataFrame."""
    validate(df)
    model = model or load_model()
    return model.predict_proba(clean(df)[FEATURES])[:, 1]


def score_batch(df: pd.DataFrame, model=None) -> pd.DataFrame:
    out = df.copy()
    out["churn_probability"] = predict_proba(df, model).round(4)
    out["risk_level"] = out["churn_probability"].map(risk_level)
    return out
