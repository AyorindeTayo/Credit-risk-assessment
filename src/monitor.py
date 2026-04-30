"""
Model Monitoring & Drift Detection Module
==========================================
Monitors production ML model performance, detects data drift
and concept drift using PSI (Population Stability Index) and
KS statistics. Triggers automated retraining alerts.

Paper: Operationalizing Machine Learning Models for Business Strategy Optimization
"""

import logging
import json
import numpy as np
import pandas as pd
from scipy import stats
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """
    Population Stability Index (PSI) — measures distribution shift.
    
    PSI < 0.10  : No significant change (stable)
    PSI 0.10-0.20: Moderate change (monitor closely)
    PSI > 0.20  : Major shift (retrain recommended)
    
    Widely used in credit risk monitoring [Basel II framework].
    """
    expected_pcts = np.histogram(expected, bins=bins)[0] / len(expected)
    actual_pcts = np.histogram(actual, bins=np.histogram(expected, bins=bins)[1])[0] / len(actual)

    # Avoid log(0)
    expected_pcts = np.where(expected_pcts == 0, 1e-6, expected_pcts)
    actual_pcts = np.where(actual_pcts == 0, 1e-6, actual_pcts)

    psi = np.sum((actual_pcts - expected_pcts) * np.log(actual_pcts / expected_pcts))
    return round(float(psi), 4)


def compute_ks_drift(reference: np.ndarray, current: np.ndarray) -> dict:
    """KS test for distribution shift between reference and current windows."""
    ks_stat, p_value = stats.ks_2samp(reference, current)
    return {
        "ks_statistic": round(ks_stat, 4),
        "p_value": round(p_value, 6),
        "drift_detected": bool(ks_stat > 0.10 and p_value < 0.05),
    }


def monitor_data_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_features: list,
    config: dict
) -> dict:
    """
    Compare feature distributions between reference (training)
    and current (production) windows to detect data drift.
    """
    psi_threshold = config["monitoring"]["drift_threshold_psi"]
    ks_threshold = config["monitoring"]["drift_threshold_ks"]

    drift_report = {
        "timestamp": datetime.utcnow().isoformat(),
        "features_monitored": len(numeric_features),
        "drifted_features": [],
        "feature_details": {},
        "overall_drift_alert": False,
    }

    for feature in numeric_features:
        if feature not in reference_df.columns or feature not in current_df.columns:
            continue

        ref_vals = reference_df[feature].dropna().values
        cur_vals = current_df[feature].dropna().values

        if len(ref_vals) < 50 or len(cur_vals) < 50:
            continue

        psi = compute_psi(ref_vals, cur_vals)
        ks = compute_ks_drift(ref_vals, cur_vals)

        feature_drift = psi > psi_threshold or ks["drift_detected"]
        drift_report["feature_details"][feature] = {
            "psi": psi,
            "ks_statistic": ks["ks_statistic"],
            "ks_p_value": ks["p_value"],
            "drift_detected": feature_drift,
            "psi_status": (
                "STABLE" if psi < 0.10 else
                "MONITOR" if psi < 0.20 else
                "RETRAIN"
            ),
        }

        if feature_drift:
            drift_report["drifted_features"].append(feature)

    drift_report["overall_drift_alert"] = len(drift_report["drifted_features"]) > 0

    if drift_report["overall_drift_alert"]:
        logger.warning(
            f"DATA DRIFT DETECTED in {len(drift_report['drifted_features'])} features: "
            f"{drift_report['drifted_features']}"
        )
    else:
        logger.info("No significant data drift detected.")

    return drift_report


def monitor_model_performance(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    baseline_auc: float,
    config: dict
) -> dict:
    """
    Monitor live model performance vs. baseline.
    Triggers alert if AUC drops below degradation threshold.
    """
    from sklearn.metrics import roc_auc_score
    current_auc = round(roc_auc_score(y_true, y_prob), 4)
    degradation = round(baseline_auc - current_auc, 4)
    threshold = config["monitoring"]["performance_degradation_threshold"]

    alert = degradation > threshold
    report = {
        "timestamp": datetime.utcnow().isoformat(),
        "baseline_auc": baseline_auc,
        "current_auc": current_auc,
        "auc_degradation": degradation,
        "degradation_threshold": threshold,
        "performance_alert": alert,
        "recommendation": "RETRAIN" if alert else "STABLE",
    }

    if alert:
        logger.warning(
            f"PERFORMANCE DEGRADATION ALERT: AUC dropped by {degradation:.4f} "
            f"(threshold={threshold}). Retraining recommended."
        )
    else:
        logger.info(f"Model performance stable. Current AUC: {current_auc}")

    return report


def run_monitoring_pipeline(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    model,
    config: dict,
    baseline_auc: float = 0.75
) -> dict:
    """
    Full monitoring pipeline:
    1. Data drift detection
    2. Model performance monitoring
    3. Combined alert generation
    """
    numeric_features = config["features"]["numeric_cols"]

    logger.info("Running data drift monitoring...")
    drift_report = monitor_data_drift(reference_df, current_df, numeric_features, config)

    # Performance monitoring (requires labels — simulate with available test data)
    target_col = config["data"]["target_column"]
    if target_col in current_df.columns:
        feature_cols = [c for c in current_df.columns
                       if c not in [target_col, "SK_ID_CURR"]]
        X_cur = current_df[feature_cols]
        y_cur = current_df[target_col].values

        try:
            y_prob = model.predict(X_cur)
            perf_report = monitor_model_performance(y_cur, y_prob, baseline_auc, config)
        except Exception as e:
            logger.warning(f"Performance monitoring skipped: {e}")
            perf_report = {"error": str(e)}
    else:
        perf_report = {"note": "No ground truth labels — monitoring on predictions only."}

    combined_report = {
        "monitoring_summary": {
            "data_drift_alert": drift_report["overall_drift_alert"],
            "drifted_features": drift_report["drifted_features"],
            "performance_alert": perf_report.get("performance_alert", False),
            "recommended_action": (
                "RETRAIN" if drift_report["overall_drift_alert"]
                or perf_report.get("performance_alert", False)
                else "STABLE"
            ),
        },
        "drift_details": drift_report,
        "performance_details": perf_report,
    }

    with open("monitoring_report.json", "w") as f:
        json.dump(combined_report, f, indent=2)
    logger.info("Monitoring report saved to monitoring_report.json")

    return combined_report


if __name__ == "__main__":
    from data_pipeline import run_data_pipeline

    splits, _, config = run_data_pipeline()
    X_train, X_val, X_test, y_train, y_val, y_test = splits

    # Simulate reference vs current distributions
    ref_df = pd.concat([X_train, y_train], axis=1)
    cur_df = pd.concat([X_test, y_test], axis=1)

    # Add mild drift to current window for demonstration
    if "EXT_SOURCE_2" in cur_df.columns:
        cur_df["EXT_SOURCE_2"] = cur_df["EXT_SOURCE_2"] * 0.85

    drift_report = monitor_data_drift(
        ref_df, cur_df, config["features"]["numeric_cols"], config
    )

    print(f"\nDrift Alert: {drift_report['overall_drift_alert']}")
    print(f"Drifted Features: {drift_report['drifted_features']}")
    print(json.dumps(drift_report["feature_details"], indent=2))
