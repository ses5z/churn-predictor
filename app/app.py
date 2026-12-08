"""Churn Predictor - Streamlit app. Run: streamlit run app/app.py"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import ROOT, load_data
from src.evaluate import CAMPAIGN_COST, LOSS_PER_CHURNER, SUCCESS_RATE, metrics_at, savings_vs_no_action
from src.explain import recommend, reference_values, top_factors
from src.features import CATEGORICAL, NUMERIC
from src.predict import InvalidInputError, load_model, risk_level, score_batch

BLUE, RED, GREY = "#1f6feb", "#e5534b", "#6b7785"
st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")
st.markdown(
    """<style>
    .block-container {padding-top: 2rem; max-width: 1100px;}
    h1, h2, h3 {color: #1b2430;}
    [data-testid="stMetric"] {background: #f3f6fb; border-radius: 10px; padding: 12px 16px;}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_data():
    return load_data()


@st.cache_data
def get_metrics():
    return json.loads((ROOT / "reports" / "metrics.json").read_text())


df, metrics, model = get_data(), get_metrics(), get_model()
page = st.sidebar.radio("Navigate", ["Overview", "Predict a customer", "Batch scoring", "Model performance", "About"])
st.sidebar.caption("Telco churn prediction · scikit-learn + Streamlit")


# ---------------------------------------------------------------- Overview
def overview():
    st.title("📉 Churn Predictor")
    st.write("Predict which telecom customers will leave, understand why, and decide what to do about it.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(df):,}")
    c2.metric("Churn rate", f"{df.Churn.mean():.1%}")
    c3.metric("Model ROC-AUC", f"{metrics['test']['roc_auc']:.2f}")
    c4.metric("Est. savings (test set)", f"{metrics['test']['savings_tl']:,.0f} TL")
    st.subheader("Key insights")
    st.markdown(
        "- **Contract matters most:** month-to-month customers churn at ~43% vs ~3% on two-year contracts.\n"
        "- **First year is critical:** churn is ~47% in the first 12 months, under 10% after four years.\n"
        "- **Payment & service:** electronic-check payers (45%), fiber customers (42%) and customers without tech support churn the most."
    )
    fig_dir = ROOT / "reports" / "figures"
    a, b = st.columns(2)
    a.image(str(fig_dir / "02_contract.png"), caption="Churn by contract type")
    b.image(str(fig_dir / "07_permutation_importance.png"), caption="Most important features")
    a.image(str(fig_dir / "03_tenure.png"), caption="Tenure of churned vs loyal customers")
    b.image(str(fig_dir / "05_payment.png"), caption="Churn by payment method")


# ------------------------------------------------------- Predict a customer
def random_customer():
    row = df.sample(1).iloc[0]
    for c in NUMERIC + CATEGORICAL:
        st.session_state[f"f_{c}"] = (int(row[c]) if c == "tenure" else float(row[c])) if c in NUMERIC else row[c]


def gauge(p):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=p * 100,
            number={"suffix": "%"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": RED if p >= 0.6 else "#d9a400" if p >= 0.3 else BLUE},
                "steps": [
                    {"range": [0, 30], "color": "#e8f0fe"},
                    {"range": [30, 60], "color": "#f6f0d8"},
                    {"range": [60, 100], "color": "#fbe3e1"},
                ],
            },
        )
    )
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=30, b=10))
    return fig


def predict_page():
    st.title("Predict a customer")
    st.button("🎲 Load random customer", on_click=random_customer)
    # First visit: fill the form with the first customer; widgets then read session_state.
    first = df.iloc[0]
    for c in NUMERIC + CATEGORICAL:
        if f"f_{c}" not in st.session_state:
            v = first[c]
            st.session_state[f"f_{c}"] = int(v) if c == "tenure" else float(v) if c in NUMERIC else v
    cols = st.columns(3)
    inputs = {}
    for i, c in enumerate(NUMERIC):
        if c == "tenure":
            inputs[c] = cols[i % 3].number_input("Tenure (months)", 0, 100, key=f"f_{c}")
        else:
            inputs[c] = cols[i % 3].number_input(c, 0.0, 10000.0, key=f"f_{c}")
    for i, c in enumerate(CATEGORICAL):
        inputs[c] = cols[i % 3].selectbox(c, sorted(df[c].unique()), key=f"f_{c}")
    row = pd.Series(inputs)
    p = float(model.predict_proba(pd.DataFrame([row]))[0, 1])
    level = risk_level(p)
    st.divider()
    a, b = st.columns([1, 1.3])
    a.plotly_chart(gauge(p), use_container_width=True)
    a.markdown(f"### Risk level: **{level}**")
    b.subheader("Top reasons")
    factors = top_factors(row, model, reference_values(df))
    for f in factors:
        b.write(f"- **{f['feature']} = {f['value']}** raises churn risk by about {f['effect'] * 100:.0f} points")
    if not factors:
        b.write("No factor stands out above a typical customer.")
    b.subheader("Recommended actions")
    for tip in recommend(row):
        b.write(f"- {tip}")


# ------------------------------------------------------------ Batch scoring
def batch_page():
    st.title("Batch scoring")
    st.write("Upload a CSV with the same columns as the sample file (no `Churn` column needed).")
    st.download_button(
        "Download sample CSV", (ROOT / "data" / "sample_customers.csv").read_bytes(), "sample_customers.csv", "text/csv"
    )
    up = st.file_uploader("Customer CSV", type="csv")
    if up is None:
        return
    try:
        scored = score_batch(pd.read_csv(up), model)
    except InvalidInputError as e:
        st.error(f"Could not score this file. {e}")
        return
    except Exception as e:  # unreadable / wrongly formatted file
        st.error(f"Could not read this file as customer data: {e}")
        return
    st.metric("High-risk customers", int((scored.risk_level == "High").sum()))
    st.subheader("Top 20 riskiest customers")
    st.dataframe(scored.sort_values("churn_probability", ascending=False).head(20), use_container_width=True)
    st.download_button(
        "Download all results (CSV)", scored.to_csv(index=False).encode(), "scored_customers.csv", "text/csv"
    )


# ------------------------------------------------------- Model performance
def performance_page():
    st.title("Model performance")
    t = metrics["test"]
    st.caption(
        f"Selected model: **{metrics['best_model']}** (best 5-fold CV PR-AUC). Numbers are on a held-out test set."
    )
    c = st.columns(5)
    for col, (name, key) in zip(
        c,
        [("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"), ("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")],
    ):
        col.metric(name, f"{t[key]:.2f}")
    st.info("Accuracy is not shown on its own: with ~27% churners, 'predict nobody churns' already scores ~73%.")
    curves = np.load(ROOT / "reports" / "curves.npz")
    preds = pd.read_csv(ROOT / "reports" / "test_predictions.csv")
    a, b = st.columns(2)
    f1 = go.Figure(go.Scatter(x=curves["fpr"], y=curves["tpr"], line=dict(color=BLUE)))
    f1.add_scatter(x=[0, 1], y=[0, 1], line=dict(color=GREY, dash="dash"), name="random")
    f1.update_layout(
        title="ROC curve",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        showlegend=False,
        height=330,
    )
    f2 = go.Figure(go.Scatter(x=curves["rec"], y=curves["prec"], line=dict(color=RED)))
    f2.update_layout(title="Precision-Recall curve", xaxis_title="Recall", yaxis_title="Precision", height=330)
    a.plotly_chart(f1, use_container_width=True)
    b.plotly_chart(f2, use_container_width=True)

    st.subheader("Cost-based threshold")
    s1, s2, s3, s4 = st.columns(4)
    loss = s1.slider("Cost of losing a customer (TL)", 500, 10000, int(LOSS_PER_CHURNER), 100)
    camp = s2.slider("Campaign cost per customer (TL)", 50, 2000, int(CAMPAIGN_COST), 50)
    succ = s3.slider("Campaign success rate", 0.05, 1.0, SUCCESS_RATE, 0.05)
    thr = s4.slider("Probability threshold", 0.05, 0.95, float(round(t["threshold"], 2)), 0.01)
    m = metrics_at(preds.y_true, preds.proba, thr)
    saving = savings_vs_no_action(preds.y_true, preds.proba, thr, loss=loss, campaign=camp, success=succ)
    st.success(
        f"At threshold {thr:.2f} we run campaigns for **{m['tp'] + m['fp']}** of {len(preds)} customers → "
        f"estimated saving **{saving:,.0f} TL** vs doing nothing."
    )
    z = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
    cm = go.Figure(
        go.Heatmap(
            z=z,
            x=["Pred. stay", "Pred. churn"],
            y=["Actual stay", "Actual churn"],
            text=z,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
        )
    )
    cm.update_layout(title="Confusion matrix at this threshold", height=320, yaxis_autorange="reversed")
    st.plotly_chart(cm, use_container_width=True)
    st.write(f"Precision {m['precision']:.2f} · Recall {m['recall']:.2f} · F1 {m['f1']:.2f}")
    st.subheader("Model comparison (5-fold CV on training data)")
    comp = pd.DataFrame(metrics["cv_comparison"]).T.rename(columns={"average_precision": "pr_auc"})
    st.dataframe(comp.round(3), use_container_width=True)


# -------------------------------------------------------------------- About
def about_page():
    st.title("About")
    st.markdown(
        """
**Project.** Predicts telecom customer churn, explains the main reasons, and suggests retention actions.

**Data.** IBM Telco Customer Churn (7,043 customers, 20 features). Sample dataset published by IBM (Apache-2.0 repository).

**Method.** scikit-learn Pipeline (scaling + one-hot encoding) → Logistic Regression, Random Forest and Gradient Boosting compared with
5-fold cross-validation → best model chosen by PR-AUC → decision threshold chosen to minimise an assumed business cost.
Explanations: permutation importance (global) and "swap to typical value" analysis (per customer). Recommendations are simple rules.

**Limitations.** One public, static dataset; cost figures are assumptions, not real company numbers; the model finds correlation, not causation;
discounts suggested by the rules are not tested for effectiveness; no monitoring for data drift.
        """
    )


{
    "Overview": overview,
    "Predict a customer": predict_page,
    "Batch scoring": batch_page,
    "Model performance": performance_page,
    "About": about_page,
}[page]()
