"""Builds notebooks/01_eda.ipynb (then executed with nbconvert)."""

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md(
    "# Telco Churn — Exploratory Data Analysis\nWhich customers leave, and what do they have in common? "
    "Every chart is followed by a short **business reading**."
)
code("""import sys; sys.path.insert(0, "..")
import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from src.data import RAW_PATH, clean, ROOT
sns.set_theme(style="whitegrid", palette=["#1f6feb", "#e5534b"])
plt.rcParams.update({"figure.dpi": 100, "axes.titlesize": 13, "axes.titleweight": "bold"})
FIG = ROOT / "reports" / "figures"
raw = pd.read_csv(RAW_PATH)
df = clean(raw)
def save(name): plt.tight_layout(); plt.savefig(FIG / name, dpi=130); plt.show()""")
md("## 1. Size and missing values")
code("""print("Shape:", raw.shape)
print("Blank TotalCharges:", (raw.TotalCharges.str.strip() == "").sum(), "rows")
print(raw[raw.TotalCharges.str.strip() == ""][["tenure", "MonthlyCharges", "TotalCharges"]].head(3))
print("Missing after cleaning:", int(df.isna().sum().sum()))""")
md(
    "7,043 customers, 20 features. `TotalCharges` is stored as text and has **11 blank values** — all customers with "
    "`tenure = 0` (just signed up, not billed yet). We convert to numbers and set them to 0. No other values are missing."
)
md("## 2. Overall churn rate")
code("""rate = df.Churn.mean()
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.bar(["Stayed", "Churned"], [1 - rate, rate], color=["#1f6feb", "#e5534b"])
for i, v in enumerate([1 - rate, rate]): ax.text(i, v + .01, f"{v:.1%}", ha="center", fontweight="bold")
ax.set_ylim(0, 1); ax.set_title("Churn rate"); ax.set_ylabel("Share of customers")
save("01_churn_rate.png")""")
md(
    "**Business reading:** about **1 in 4 customers (26.5%) leaves**. The classes are imbalanced, so plain accuracy is misleading "
    "(a model saying 'nobody leaves' would be 73.5% accurate and useless) → we judge models with PR-AUC/recall and costs."
)
md("## 3. Contract type")
code("""c = df.groupby("Contract").Churn.mean().reindex(["Month-to-month", "One year", "Two year"])
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.bar(c.index, c.values, color="#e5534b")
for i, v in enumerate(c.values): ax.text(i, v + .01, f"{v:.1%}", ha="center", fontweight="bold")
ax.set_title("Churn rate by contract"); ax.set_ylabel("Churn rate")
save("02_contract.png")""")
md(
    "**Business reading:** month-to-month customers churn at 42.7% vs 2.8% for two-year contracts (**~15x more**). "
    "→ Moving customers to longer contracts is the single biggest retention lever."
)
md("## 4. Tenure")
code("""fig, ax = plt.subplots(figsize=(7, 3.8))
sns.histplot(data=df, x="tenure", hue=df.Churn.map({0: "Stayed", 1: "Churned"}), bins=36, multiple="layer", alpha=.6,
             palette={"Stayed": "#1f6feb", "Churned": "#e5534b"}, ax=ax)
ax.set_title("Customer tenure (months)"); ax.set_xlabel("Tenure (months)")
save("03_tenure.png")""")
md(
    "**Business reading:** churners are concentrated in the first months (median tenure 10 vs 38 for loyal customers); churn is 47% in year 1 "
    "and under 10% after year 4. → The first 12 months are the critical window: invest in onboarding and early offers."
)
md("## 5. Monthly charges")
code("""fig, ax = plt.subplots(figsize=(6, 3.8))
sns.boxplot(data=df, x=df.Churn.map({0: "Stayed", 1: "Churned"}), y="MonthlyCharges",
            palette={"Stayed": "#1f6feb", "Churned": "#e5534b"}, ax=ax)
ax.set_xlabel(""); ax.set_title("Monthly charges by outcome")
save("04_monthly_charges.png")""")
md(
    "**Business reading:** churners pay more (median ~80 vs ~64 per month). → Expensive plans without visible value are a risk; "
    "offer plan reviews/discounts to high-bill customers."
)
md("## 6. Payment method")
code("""p = df.groupby("PaymentMethod").Churn.mean().sort_values()
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.barh(p.index, p.values, color="#e5534b")
for i, v in enumerate(p.values): ax.text(v + .005, i, f"{v:.1%}", va="center", fontweight="bold")
ax.set_title("Churn rate by payment method"); ax.set_xlim(0, .55)
save("05_payment.png")""")
md(
    "**Business reading:** electronic-check payers churn at 45% vs ~15-17% for automatic card/bank payments. "
    "→ Nudging customers to automatic payment (small bill credit) is cheap and likely effective."
)
md("## 7. Internet service and tech support")
code("""fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
i = df.groupby("InternetService").Churn.mean()
axes[0].bar(i.index, i.values, color="#e5534b"); axes[0].set_title("Churn by internet service")
t = df[df.InternetService != "No"].groupby("TechSupport").Churn.mean()
axes[1].bar(t.index, t.values, color="#1f6feb"); axes[1].set_title("Churn by tech support (internet users)")
for ax in axes:
    for p in ax.patches: ax.text(p.get_x() + p.get_width() / 2, p.get_height() + .01, f"{p.get_height():.1%}", ha="center", fontweight="bold")
save("06_internet_support.png")""")
md(
    "**Business reading:** fiber customers churn at 42% (vs 19% DSL), and internet customers *without* tech support churn at 42% vs 15% *with* it. "
    "→ Fiber quality/price needs attention, and a free tech-support trial is a promising retention tool."
)
md(
    "## Summary\n1. Contract type, tenure and payment method are the strongest signals.\n"
    "2. New, month-to-month, electronic-check, fiber customers without support are the riskiest segment.\n"
    "3. The model in `src/train.py` learns these patterns; `src/explain.py` turns them into actions."
)
nb.cells = C
nbf.write(nb, "01_eda.ipynb")
