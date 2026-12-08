"""Train 3 models, compare with 5-fold CV, pick the best, save everything.

Run:  python -m src.train
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from src.data import RANDOM_STATE, ROOT, load_data, split_data
from src.evaluate import (
    CAMPAIGN_COST,
    LOSS_PER_CHURNER,
    SUCCESS_RATE,
    best_threshold,
    metrics_at,
    ranking_metrics,
    savings_vs_no_action,
)
from src.features import build_preprocessor

MODEL_PATH = ROOT / "models" / "churn_model.joblib"
REPORTS = ROOT / "reports"


def make_models() -> dict:
    """class_weight='balanced' makes the models pay more attention to the rare
    churners. HistGradientBoosting gets the same via class_weight too."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True)),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=5,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_depth=3,
                        learning_rate=0.05,
                        max_iter=200,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

    # 1) Compare models using cross-validation on the TRAIN set only.
    comparison = {}
    for name, pipe in make_models().items():
        res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            n_jobs=1,
            scoring=["roc_auc", "average_precision", "precision", "recall", "f1"],
        )
        comparison[name] = {
            m: float(res[f"test_{m}"].mean()) for m in ["roc_auc", "average_precision", "precision", "recall", "f1"]
        }
        print(name, {k: round(v, 3) for k, v in comparison[name].items()})

    # 2) Best model = highest CV PR-AUC (PR-AUC suits imbalanced data).
    best_name = max(comparison, key=lambda n: comparison[n]["average_precision"])
    best = make_models()[best_name]

    # 3) Pick the cost-minimising threshold from out-of-fold TRAIN predictions
    #    (never look at the test set to tune anything).
    oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = best_threshold(y_train, oof)

    # 4) Fit on all training data, evaluate once on the untouched test set.
    best.fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]
    test = {**ranking_metrics(y_test, proba), **metrics_at(y_test, proba, threshold)}
    test["default_0.5"] = metrics_at(y_test, proba, 0.5)
    test["accuracy_all_no"] = float(1 - y_test.mean())  # accuracy of "nobody churns"
    test["savings_tl"] = savings_vs_no_action(y_test, proba, threshold)

    joblib.dump(best, MODEL_PATH)
    REPORTS.mkdir(exist_ok=True)
    metrics = {
        "best_model": best_name,
        "cv_comparison": comparison,
        "test": test,
        "assumptions": {
            "loss_per_churner_tl": LOSS_PER_CHURNER,
            "campaign_cost_tl": CAMPAIGN_COST,
            "success_rate": SUCCESS_RATE,
        },
        "n_train": len(X_train),
        "n_test": len(X_test),
        "churn_rate": float(df["Churn"].mean()),
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Test-set predictions: the app uses these for ROC/PR/cost-slider pages.
    pd.DataFrame({"y_true": y_test.values, "proba": proba}).to_csv(REPORTS / "test_predictions.csv", index=False)
    fpr, tpr, _ = roc_curve(y_test, proba)
    prec, rec, _ = precision_recall_curve(y_test, proba)
    print(
        f"Best: {best_name}; threshold={threshold:.2f}; test={ {k: round(v, 3) for k, v in test.items() if isinstance(v, float)} }"
    )
    np.savez(REPORTS / "curves.npz", fpr=fpr, tpr=tpr, prec=prec, rec=rec)


if __name__ == "__main__":
    main()
