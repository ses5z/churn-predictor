"""Explainability: global importance, per-customer reasons, recommendations."""
import pandas as pd
from sklearn.inspection import permutation_importance

from src.data import ROOT, load_data, split_data
from src.features import CATEGORICAL, FEATURES, NUMERIC
from src.predict import load_model

FIG = ROOT / "reports" / "figures"


def global_importance(model, X_test, y_test, n_repeats: int = 10) -> pd.DataFrame:
    """Permutation importance: shuffle one column, see how much ROC-AUC drops.
    Big drop = the model relies on that column."""
    r = permutation_importance(model, X_test[FEATURES], y_test, scoring="roc_auc",
                               n_repeats=n_repeats, random_state=42)
    return (pd.DataFrame({"feature": FEATURES, "importance": r.importances_mean, "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def reference_values(df: pd.DataFrame) -> dict:
    """A 'typical customer': median for numbers, most common value for categories."""
    ref = {c: df[c].median() for c in NUMERIC}
    ref.update({c: df[c].mode()[0] for c in CATEGORICAL})
    return ref


def top_factors(row: pd.Series, model, reference: dict, k: int = 3) -> list[dict]:
    """For one customer: swap each feature for the typical value and watch the
    churn probability. Features whose swap lowers the risk most are the ones
    pushing this customer towards churn."""
    base = model.predict_proba(pd.DataFrame([row[FEATURES]]))[0, 1]
    rows = []
    for f in FEATURES:
        alt = row[FEATURES].copy()
        alt[f] = reference[f]
        rows.append(alt)
    alt_p = model.predict_proba(pd.DataFrame(rows))[:, 1]
    effects = pd.DataFrame({"feature": FEATURES, "value": [row[f] for f in FEATURES], "effect": base - alt_p})
    effects = effects[effects["effect"] > 0].sort_values("effect", ascending=False).head(k)
    return effects.to_dict("records")


def recommend(row) -> list[str]:
    """Simple rule-based retention actions."""
    tips = []
    if row["Contract"] == "Month-to-month" and row["MonthlyCharges"] >= 70:
        tips.append("Offer a 10% discount for moving to a 1-year contract.")
    elif row["Contract"] == "Month-to-month":
        tips.append("Promote a 1-year contract with a small loyalty perk.")
    if row["InternetService"] != "No" and row["TechSupport"] == "No":
        tips.append("Offer a free tech-support trial.")
    if row["InternetService"] == "Fiber optic" and row["OnlineSecurity"] == "No":
        tips.append("Bundle free online security for 3 months for fiber customers.")
    if row["PaymentMethod"] == "Electronic check":
        tips.append("Encourage automatic payment (card / bank transfer) with a one-off bill credit.")
    if row["tenure"] <= 6:
        tips.append("Start an onboarding check-in call within the first months.")
    if row["MonthlyCharges"] >= 90:
        tips.append("Review the plan: suggest a cheaper bundle that fits actual usage.")
    return tips or ["No special action needed: keep monitoring."]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = load_model()
    _, X_test, _, y_test = split_data(load_data())
    imp = global_importance(model, X_test, y_test)
    imp.to_csv(ROOT / "reports" / "permutation_importance.csv", index=False)
    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(top["feature"], top["importance"], color="#1f6feb")
    ax.set_xlabel("Drop in ROC-AUC when column is shuffled")
    ax.set_title("What drives churn? (permutation importance)")
    fig.tight_layout()
    fig.savefig(FIG / "07_permutation_importance.png", dpi=130)
    print(imp.head(8))


if __name__ == "__main__":
    main()
