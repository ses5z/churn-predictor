"""Metrics and the business-cost threshold."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Business assumptions (all in TL, editable in the app):
LOSS_PER_CHURNER = 3000.0  # revenue lost when a customer leaves
CAMPAIGN_COST = 300.0  # cost of one retention offer
SUCCESS_RATE = 0.40  # share of targeted churners we manage to keep


def metrics_at(y, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def ranking_metrics(y, proba) -> dict:
    """Threshold-free metrics."""
    return {"roc_auc": float(roc_auc_score(y, proba)), "pr_auc": float(average_precision_score(y, proba))}


def total_cost(y, proba, threshold, loss=LOSS_PER_CHURNER, campaign=CAMPAIGN_COST, success=SUCCESS_RATE) -> float:
    """Total cost of acting on everyone with proba >= threshold.

    - flagged customer: we pay the campaign; if they were a churner we still lose
      them with probability (1 - success).
    - unflagged churner: we lose them completely.
    - unflagged loyal customer: no cost.
    """
    y = np.asarray(y)
    flag = np.asarray(proba) >= threshold
    cost = flag.sum() * campaign
    cost += ((flag & (y == 1)).sum()) * (1 - success) * loss
    cost += ((~flag) & (y == 1)).sum() * loss
    return float(cost)


def cost_curve(y, proba, **kw):
    ts = np.linspace(0, 1, 101)
    return ts, np.array([total_cost(y, proba, t, **kw) for t in ts])


def best_threshold(y, proba, **kw) -> float:
    ts, costs = cost_curve(y, proba, **kw)
    return float(ts[int(np.argmin(costs))])


def savings_vs_no_action(y, proba, threshold, **kw) -> float:
    loss = kw.get("loss", LOSS_PER_CHURNER)
    return float(np.asarray(y).sum() * loss - total_cost(y, proba, threshold, **kw))
