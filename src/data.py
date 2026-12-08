"""Load and clean the IBM Telco Customer Churn data."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
RANDOM_STATE = 42  # fixed seed -> same split every run


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy.

    - TotalCharges arrives as text; 11 rows are blank strings (brand-new
      customers with tenure 0 who have not been billed yet). We convert to
      numbers and fill those with 0.0, which is what they really are.
    - Churn "Yes"/"No" -> 1/0 when the column exists (batch files have none).
    - SeniorCitizen 0/1 -> "No"/"Yes" so it is treated like other yes/no columns.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["SeniorCitizen"] = (
        df["SeniorCitizen"].map({0: "No", 1: "Yes", "0": "No", "1": "Yes"}).fillna(df["SeniorCitizen"])
    )
    if "Churn" in df.columns:
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0, 1: 1, 0: 0})
    if "customerID" in df.columns:
        df = df.drop(columns="customerID")  # an ID carries no signal
    return df


def load_data(path: Path = RAW_PATH) -> pd.DataFrame:
    return clean(pd.read_csv(path))


def split_data(df: pd.DataFrame, test_size: float = 0.2):
    """Stratified split: train and test keep the same churn ratio."""
    X, y = df.drop(columns="Churn"), df["Churn"]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)
