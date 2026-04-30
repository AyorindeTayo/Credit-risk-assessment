"""
Model Evaluation Module
========================
Evaluates the trained model on the held-out test set,
computing both ML performance metrics and business KPIs.

Paper: Operationalizing Machine Learning Models for Business Strategy Optimization
"""

import json
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_recall_curve,
    roc_curve, confusion_matrix, classification_report
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def evaluate_on_test_set(model, X_test, y_test, config: dict) -> dict:
    """
    Full evaluation on held-out test set.
    Returns dict of ML metrics and business KPIs.
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    threshold = config["business"]["approval_threshold"]
    y_pred = (y_prob >= threshold).astype(int)

    auc = round(roc_auc_score(y_test, y_prob), 4)
    f1 = round(f1_score(y_test, y_pred), 4)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    biz = config["business"]
    avg_loan = biz["average_loan_amount"]

    # Business impact computation
    avoided_losses = tp * avg_loan * biz["loss_rate_bad_loan"]
    incurred_losses = fn * avg_loan * biz["loss_rate_bad_loan"]
    good_revenue = tn * avg_loan * biz["profit_margin_good_loan"]
    net_profit = good_revenue + avoided_losses - incurred_losses

    results = {
        "test_auc": auc,
        "test_f1": f1,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "business_kpis": {
            "net_expected_profit": round(net_profit, 2),
            "avoided_default_loss": round(avoided_losses, 2),
            "incurred_loss": round(incurred_losses, 2),
            "good_loan_revenue": round(good_revenue, 2),
            "default_detection_rate_pct": round(tp / (tp + fn) * 100, 1),
            "false_approval_rate_pct": round(fp / (fp + tn) * 100, 1),
        }
    }

    logger.info(
        f"\n===== TEST SET RESULTS =====\n"
        f"AUC-ROC     : {auc}\n"
        f"F1-Score    : {f1}\n"
        f"\n===== BUSINESS IMPACT =====\n"
        f"Net Profit  : R{net_profit:,.2f}\n"
        f"Avoided Loss: R{avoided_losses:,.2f}\n"
        f"Default Detection Rate: {results['business_kpis']['default_detection_rate_pct']}%\n"
    )
    return results, y_prob


def plot_roc_curve(y_test, y_prob, save_path="roc_curve.png"):
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color="steelblue", lw=2, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Credit Risk Model")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"ROC curve saved to {save_path}")


def plot_business_kpis(results: dict, save_path="business_kpis.png"):
    """Plot business KPI bar chart."""
    kpis = results["business_kpis"]
    labels = ["Net Profit", "Avoided Loss", "Good Loan Revenue", "Incurred Loss"]
    values = [
        kpis["net_expected_profit"],
        kpis["avoided_default_loss"],
        kpis["good_loan_revenue"],
        kpis["incurred_loss"],
    ]
    colors = ["#2ecc71", "#3498db", "#9b59b6", "#e74c3c"]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(labels, values, color=colors, edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.01,
            f"R{val:,.0f}", ha="center", va="bottom", fontsize=9
        )
    plt.title("Business KPIs — MLOps Credit Risk Pipeline", fontsize=13)
    plt.ylabel("Amount (ZAR)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Business KPI chart saved to {save_path}")


if __name__ == "__main__":
    from data_pipeline import run_data_pipeline
    from train import train_model
    import joblib

    splits, _, config = run_data_pipeline()
    X_train, X_val, X_test, y_train, y_val, y_test = splits
    model, run_id, _ = train_model(config, X_train, y_train, X_val, y_val)

    results, y_prob = evaluate_on_test_set(model, X_test, y_test, config)
    plot_roc_curve(y_test, y_prob)
    plot_business_kpis(results)

    with open("test_evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nEvaluation complete. Results saved.")
