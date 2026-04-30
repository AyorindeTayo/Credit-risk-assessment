"""
Model Training Module with MLflow Experiment Tracking
======================================================
Trains XGBoost credit risk classifier with full MLflow
lifecycle management: parameter logging, metric tracking,
model registration, and artifact versioning.

Paper: Operationalizing Machine Learning Models for Business Strategy Optimization
"""

import os
import json
import logging
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score,
    recall_score, classification_report, confusion_matrix
)
from scipy import stats

from data_pipeline import run_data_pipeline, load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Compute Kolmogorov-Smirnov (KS) statistic — standard credit risk metric.
    Measures maximum separation between default and non-default score distributions.
    """
    pos_scores = y_prob[y_true == 1]
    neg_scores = y_prob[y_true == 0]
    ks_stat, _ = stats.ks_2samp(pos_scores, neg_scores)
    return round(ks_stat, 4)


def compute_expected_profit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    avg_loan: float,
    profit_margin: float,
    loss_rate: float
) -> dict:
    """
    Compute Expected Profit — key business KPI linking ML output to financial impact.
    
    Formula:
        Profit = TP * avg_loan * profit_margin
        Loss   = FN * avg_loan * loss_rate
        Net    = Profit - Loss
    """
    y_pred = (y_prob >= threshold).astype(int)
    # From lender's perspective: 0 = approved (good), 1 = default
    # TP = correctly identified defaults (rejected) -> avoided loss
    # FN = missed defaults (approved) -> incurred loss
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    avoided_losses = tp * avg_loan * loss_rate
    incurred_losses = fn * avg_loan * loss_rate
    revenue_from_good = tn * avg_loan * profit_margin
    missed_revenue = fp * avg_loan * profit_margin

    net_profit = revenue_from_good + avoided_losses - incurred_losses - missed_revenue
    return {
        "true_positives": int(tp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "avoided_default_loss": round(avoided_losses, 2),
        "incurred_default_loss": round(incurred_losses, 2),
        "revenue_from_approved": round(revenue_from_good, 2),
        "net_expected_profit": round(net_profit, 2),
    }


def train_model(config: dict, X_train, y_train, X_val, y_val):
    """
    Train XGBoost classifier with SMOTE oversampling.
    All parameters, metrics, and model artifacts logged to MLflow.
    """
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    hp = config["model"]["hyperparameters"]

    with mlflow.start_run(run_name="xgboost_credit_risk_v1") as run:
        logger.info(f"MLflow run ID: {run.info.run_id}")

        # Log all hyperparameters
        mlflow.log_params(hp)
        mlflow.log_param("model_algorithm", config["model"]["algorithm"])
        mlflow.log_param("smote_oversampling", True)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("val_size", len(X_val))

        # Handle class imbalance with SMOTE
        logger.info("Applying SMOTE to handle class imbalance...")
        smote = SMOTE(random_state=config["data"]["random_state"])
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
        logger.info(
            f"Post-SMOTE class distribution: "
            f"{dict(zip(*np.unique(y_train_res, return_counts=True)))}"
        )

        # Train model
        logger.info("Training XGBoost model...")
        model = XGBClassifier(
            n_estimators=hp["n_estimators"],
            max_depth=hp["max_depth"],
            learning_rate=hp["learning_rate"],
            subsample=hp["subsample"],
            colsample_bytree=hp["colsample_bytree"],
            scale_pos_weight=hp.get("scale_pos_weight", 10),
            eval_metric=hp.get("eval_metric", "auc"),
            random_state=hp.get("random_state", 42),
            n_jobs=-1,
        )
        model.fit(
            X_train_res, y_train_res,
            eval_set=[(X_val, y_val)],
            verbose=50,
        )

        # Evaluation on validation set
        y_val_prob = model.predict_proba(X_val)[:, 1]
        y_val_pred = (y_val_prob >= config["business"]["approval_threshold"]).astype(int)

        auc = round(roc_auc_score(y_val, y_val_prob), 4)
        ks  = compute_ks_statistic(y_val.values, y_val_prob)
        f1  = round(f1_score(y_val, y_val_pred), 4)
        precision = round(precision_score(y_val, y_val_pred, zero_division=0), 4)
        recall    = round(recall_score(y_val, y_val_pred), 4)

        # Business KPIs
        biz = config["business"]
        profit_metrics = compute_expected_profit(
            y_val.values, y_val_prob,
            threshold=biz["approval_threshold"],
            avg_loan=biz["average_loan_amount"],
            profit_margin=biz["profit_margin_good_loan"],
            loss_rate=biz["loss_rate_bad_loan"],
        )

        # Log all metrics
        mlflow.log_metrics({
            "val_auc": auc,
            "val_ks_statistic": ks,
            "val_f1": f1,
            "val_precision": precision,
            "val_recall": recall,
            **{f"business_{k}": v for k, v in profit_metrics.items()
               if isinstance(v, (int, float))},
        })

        logger.info(
            f"\nValidation Metrics:\n"
            f"  AUC-ROC      : {auc}\n"
            f"  KS Statistic : {ks}\n"
            f"  F1-Score     : {f1}\n"
            f"  Precision    : {precision}\n"
            f"  Recall       : {recall}\n"
            f"\nBusiness KPIs:\n"
            f"  Net Expected Profit : R{profit_metrics['net_expected_profit']:,.2f}\n"
            f"  Avoided Losses      : R{profit_metrics['avoided_default_loss']:,.2f}\n"
        )

        # Log feature importances as artifact
        feat_importance = pd.DataFrame({
            "feature": X_train.columns,
            "importance": model.feature_importances_
        }).sort_values("importance", ascending=False)
        feat_importance.to_csv("feature_importances.csv", index=False)
        mlflow.log_artifact("feature_importances.csv")

        # Log business metrics as artifact
        with open("business_kpis.json", "w") as f:
            json.dump(profit_metrics, f, indent=2)
        mlflow.log_artifact("business_kpis.json")

        # Register model in MLflow Model Registry
        model_uri = f"runs:/{run.info.run_id}/model"
        mlflow.xgboost.log_model(
            model, "model",
            registered_model_name=config["mlflow"]["model_registry_name"]
        )

        logger.info(
            f"Model registered as '{config['mlflow']['model_registry_name']}' "
            f"in MLflow Model Registry."
        )

        return model, run.info.run_id, auc


if __name__ == "__main__":
    splits, data_hash, config = run_data_pipeline()
    X_train, X_val, X_test, y_train, y_val, y_test = splits

    model, run_id, val_auc = train_model(config, X_train, y_train, X_val, y_val)
    print(f"\nTraining complete. MLflow Run ID: {run_id} | Val AUC: {val_auc}")
