import pandas as pd
import pytest

from src.data import RAW_PATH, clean, load_data, split_data
from src.explain import recommend
from src.features import CATEGORICAL, FEATURES, NUMERIC
from src.predict import InvalidInputError, load_model, predict_proba, score_batch


def test_total_charges_cleaning():
    raw = pd.read_csv(RAW_PATH)
    assert not pd.api.types.is_numeric_dtype(raw.TotalCharges)  # text with blanks
    df = clean(raw)
    assert pd.api.types.is_float_dtype(df.TotalCharges)
    assert df.TotalCharges.isna().sum() == 0
    assert (df.loc[raw.TotalCharges.str.strip() == "", "TotalCharges"] == 0).all()
    assert set(df.Churn.unique()) == {0, 1} and "customerID" not in df


def test_split_is_stratified_and_reproducible():
    df = load_data()
    X1, _, y1, yt1 = split_data(df)
    X2, *_ = split_data(df)
    assert X1.index.equals(X2.index)
    assert abs(y1.mean() - yt1.mean()) < 0.01


def test_pipeline_runs_with_expected_columns():
    model = load_model()
    df = load_data().head(20)
    assert list(df[FEATURES].columns) == NUMERIC + CATEGORICAL
    assert model.predict_proba(df[FEATURES]).shape == (20, 2)


def test_probabilities_between_0_and_1():
    p = predict_proba(pd.read_csv(RAW_PATH).head(50))
    assert ((p >= 0) & (p <= 1)).all()


def test_recommendation_rules():
    base = load_data().iloc[0].copy()
    base.update(
        {
            "Contract": "Month-to-month",
            "MonthlyCharges": 95.0,
            "InternetService": "DSL",
            "TechSupport": "No",
            "PaymentMethod": "Mailed check",
            "tenure": 30,
        }
    )
    tips = " ".join(recommend(base))
    assert "10% discount" in tips and "tech-support" in tips
    safe = base.copy()
    safe.update({"Contract": "Two year", "TechSupport": "Yes", "MonthlyCharges": 40.0})
    assert recommend(safe) == ["No special action needed: keep monitoring."]


def test_batch_scoring_bad_csv_gives_clear_error():
    bad = pd.DataFrame({"foo": [1], "bar": [2]})
    with pytest.raises(InvalidInputError, match="Missing required columns"):
        score_batch(bad)


def test_batch_scoring_good_csv():
    out = score_batch(pd.read_csv("data/sample_customers.csv"))
    assert {"churn_probability", "risk_level"} <= set(out.columns) and len(out) == 50
