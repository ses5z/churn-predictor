# Churn Predictor

Predicts which telecom customers will churn, explains why, and recommends retention actions. scikit-learn + Streamlit.

![CI](https://github.com/ses5z/churn-predictor/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)
![Streamlit](https://img.shields.io/badge/streamlit-app-red)

**[Try the live app](https://ses5z-churn-predictor.streamlit.app/)** (hosted on Streamlit Community Cloud)

**[Read the analysis](https://ses5z.github.io/churn-predictor/)** (EDA notebook as a web page)

| Predict a customer | Model performance |
|---|---|
| ![predict](docs/predict_a_customer.png) | ![performance](docs/model_performance.png) |

## Business problem

Winning a new customer costs far more than keeping one. A telecom company wants to find customers likely to leave
**before** they do, understand the reasons, and spend its limited retention budget where it pays off.

## Key insights (from the EDA)

1. **Contract type:** month-to-month customers churn at 42.7% vs 2.8% for two-year contracts (~15x).
2. **First year is critical:** churn is 47% for tenure ≤ 12 months and under 10% after 4 years.
3. **Payment method:** electronic-check payers churn at 45% vs 15–17% for automatic payments.
4. **Fiber & support:** fiber customers churn at 42% (DSL 19%); internet customers without tech support churn at 42% vs 15% with it.
5. Churners pay more per month (median ≈ 80 vs 64).

## Approach

```mermaid
flowchart LR
    A[IBM Telco CSV] --> B[Cleaning<br/>TotalCharges fix]
    B --> C[Stratified train/test split]
    C --> D[Pipeline: scale + one-hot]
    D --> E[3 models, 5-fold CV]
    E --> F[Best model by PR-AUC]
    F --> G[Cost-based threshold<br/>from out-of-fold predictions]
    G --> H[Test-set evaluation]
    F --> I[Permutation importance<br/>per-customer reasons]
    I --> J[Rule-based recommendations]
    H --> K[Streamlit app]
    J --> K
```

## Results

5-fold cross-validation on the training set (80%):

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.846 | 0.660 | 0.517 | 0.801 | 0.628 |
| Random Forest | 0.846 | 0.654 | 0.540 | 0.763 | 0.632 |
| **Gradient Boosting** (selected) | **0.847** | **0.667** | 0.523 | 0.801 | 0.633 |

Held-out test set (1,409 customers), threshold 0.48: ROC-AUC **0.843**, PR-AUC **0.661**, precision 0.506, recall 0.810, F1 0.623.
Confusion matrix: TN 739 · FP 296 · FN 71 · TP 303.

**Why not accuracy?** 73.5% of customers stay, so a useless model that says "nobody churns" is already 73.5% accurate while catching
zero churners. Precision, recall, PR-AUC and the business cost say much more.

The three models are very close; the simple Logistic Regression is almost as good, which is common on this kind of tabular data.

## Business impact

> **Note:** the cost figures below are **illustrative assumptions**, not real company data. They show how a business would pick a threshold; plug in your own numbers with the sliders in the app.

Assumptions (all adjustable with sliders in the app):

- Losing a customer costs **3,000 TL**; a retention campaign costs **300 TL** per customer; it saves **40%** of the churners it reaches.
- Cost of acting on a customer = campaign cost (+ remaining loss if churner); an unflagged churner costs the full 3,000 TL.

The threshold with the lowest total cost on out-of-fold training predictions is **0.48**. On the test set this means campaigns for
599 of 1,409 customers and an estimated saving of **≈ 183,900 TL** vs doing nothing *(under these illustrative assumptions)*.

## How to run

```bash
make setup   # virtual env + dependencies + Chromium for the smoke test
make train   # trains models, writes models/ and reports/
make test    # pytest
make app     # opens the Streamlit app
```

Re-run the notebook: `python notebooks/build_eda.py` then execute `notebooks/01_eda.ipynb`.

## Project structure

```
data/raw/            IBM Telco CSV;  data/sample_customers.csv  sample for batch scoring
notebooks/           01_eda.ipynb (+ build_eda.py that generates it)
src/                 data, features, train, evaluate, predict, explain
app/app.py           Streamlit app (5 pages)
models/              saved pipeline (joblib, < 1 MB)
reports/             metrics.json, figures/, curves
tests/               pytest + Playwright smoke test (screenshots -> docs/)
```

## Limitations

- One static public dataset (US-style telecom); real data would differ and drift over time.
- Cost numbers are assumptions, not a real company's. Campaign success rate is a guess.
- The model finds correlation, not causation; recommended discounts are rules of thumb, not tested interventions.
- Probabilities come from a model trained with `class_weight="balanced"`, so they are not perfectly calibrated; thresholds are tuned empirically.

## Design decisions

- **Data location:** the project lives in `~/churn` as requested.
- **Python 3.12** virtual environment (`uv`), exact versions pinned (the saved model needs the same scikit-learn version).
- **No SHAP:** permutation importance (global) plus a "swap each feature for a typical value" analysis (per customer) is simpler to explain
  and needs no extra dependency. Trade-off: less theoretically rigorous than SHAP.
- **Class imbalance:** `class_weight="balanced"` plus a cost-based threshold.
- **Model selection:** by CV PR-AUC. The threshold is tuned on out-of-fold training predictions, never on the test set.
- **Currency:** TL, as the app is meant for a Turkish business audience, although the dataset prices are unitless/USD-like.
- **Risk levels:** Low < 30%, Medium 30–60%, High ≥ 60% (simple fixed buckets); separate from the cost threshold.
- **Model file committed** (< 1 MB), so the app starts instantly.
- **Streamlit Cloud:** `requirements.txt` holds runtime packages only; dev tools are in `requirements-dev.txt`.
- **Smoke test** skips itself when Chromium is not installed (e.g. in CI), so CI stays fast.

## Data source & license

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) sample dataset, from IBM's `telco-customer-churn-on-icp4d`
repository (Apache-2.0 licensed repository). Saved at `data/raw/Telco-Customer-Churn.csv`.

Code license: [MIT](LICENSE) © 2026 Yusuf Cem Yılmaz.
