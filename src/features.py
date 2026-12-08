"""Column definitions and the preprocessing step (kept inside the Pipeline
so scaling/encoding is learned from training data only -> no leakage)."""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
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
]
FEATURES = NUMERIC + CATEGORICAL


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Scale numbers (useful for Logistic Regression), one-hot encode categories."""
    num = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        [
            ("num", num, NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )
