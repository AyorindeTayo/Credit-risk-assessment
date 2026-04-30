"""
Model Serving API
=================
Flask REST API for real-time credit risk inference.
Loads registered model from MLflow Model Registry.

Endpoints:
  GET  /health       - Health check
  GET  /model/info   - Model version and metadata
  POST /predict      - Single loan application scoring
  POST /predict/batch - Batch scoring

Paper: Operationalizing Machine Learning Models for Business Strategy Optimization
"""

import os
import logging
import json
import time
from datetime import datetime
import numpy as np
import pandas as pd
import mlflow.pyfunc
from flask import Flask, request, jsonify

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Global model handle
_model = None
_model_version = None
_model_loaded_at = None

EXPECTED_FEATURES = [
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "DAYS_BIRTH", "DAYS_EMPLOYED", "EXT_SOURCE_1", "EXT_SOURCE_2",
    "EXT_SOURCE_3", "DAYS_ID_PUBLISH", "CODE_GENDER", "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS", "AGE_YEARS", "EMPLOYMENT_YEARS",
    "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "EXT_SOURCE_MEAN"
]


def load_model_from_registry():
    """Load the latest production model from MLflow Model Registry."""
    global _model, _model_version, _model_loaded_at
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    model_name = os.getenv("MODEL_REGISTRY_NAME", "CreditRiskModel")
    mlflow.set_tracking_uri(tracking_uri)

    try:
        model_uri = f"models:/{model_name}/Production"
        _model = mlflow.pyfunc.load_model(model_uri)
        _model_version = "Production"
        _model_loaded_at = datetime.utcnow().isoformat()
        logger.info(f"Model loaded from registry: {model_uri}")
    except Exception as e:
        logger.warning(f"Could not load from registry ({e}). Trying 'latest'...")
        try:
            model_uri = f"models:/{model_name}/1"
            _model = mlflow.pyfunc.load_model(model_uri)
            _model_version = "v1"
            _model_loaded_at = datetime.utcnow().isoformat()
        except Exception as e2:
            logger.error(f"Model load failed: {e2}")
            _model = None


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy" if _model is not None else "model_not_loaded",
        "timestamp": datetime.utcnow().isoformat(),
        "model_version": _model_version,
    }), 200 if _model else 503


@app.route("/model/info", methods=["GET"])
def model_info():
    """Return model metadata."""
    return jsonify({
        "model_name": "CreditRiskModel",
        "model_version": _model_version,
        "loaded_at": _model_loaded_at,
        "expected_features": EXPECTED_FEATURES,
        "output": "default_probability (0.0 - 1.0)",
        "threshold": 0.35,
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Single loan application scoring endpoint.
    
    Request body (JSON):
    {
        "AMT_INCOME_TOTAL": 135000,
        "AMT_CREDIT": 406597,
        "AMT_ANNUITY": 24700,
        ...
    }
    
    Response:
    {
        "default_probability": 0.12,
        "risk_decision": "APPROVE",
        "risk_band": "LOW",
        "inference_time_ms": 8.2
    }
    """
    if _model is None:
        return jsonify({"error": "Model not loaded"}), 503

    start = time.time()
    try:
        data = request.get_json(force=True)
        df = pd.DataFrame([data])

        # Fill missing features with 0
        for col in EXPECTED_FEATURES:
            if col not in df.columns:
                df[col] = 0.0

        df = df[EXPECTED_FEATURES]
        prob = float(_model.predict(df)[0])

        # Business decision logic
        threshold = float(os.getenv("APPROVAL_THRESHOLD", "0.35"))
        decision = "REJECT" if prob >= threshold else "APPROVE"
        risk_band = (
            "HIGH" if prob >= 0.5 else
            "MEDIUM" if prob >= 0.25 else
            "LOW"
        )
        inference_ms = round((time.time() - start) * 1000, 2)

        logger.info(f"Prediction: prob={prob:.4f}, decision={decision}, latency={inference_ms}ms")

        return jsonify({
            "default_probability": round(prob, 4),
            "risk_decision": decision,
            "risk_band": risk_band,
            "approval_threshold": threshold,
            "inference_time_ms": inference_ms,
            "timestamp": datetime.utcnow().isoformat(),
        })

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({"error": str(e)}), 400


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Batch scoring endpoint for multiple loan applications.
    Accepts a JSON list of application records.
    """
    if _model is None:
        return jsonify({"error": "Model not loaded"}), 503

    start = time.time()
    try:
        records = request.get_json(force=True)
        df = pd.DataFrame(records)

        for col in EXPECTED_FEATURES:
            if col not in df.columns:
                df[col] = 0.0
        df = df[EXPECTED_FEATURES]

        probs = _model.predict(df).tolist()
        threshold = float(os.getenv("APPROVAL_THRESHOLD", "0.35"))

        results = []
        for i, prob in enumerate(probs):
            results.append({
                "record_index": i,
                "default_probability": round(prob, 4),
                "risk_decision": "REJECT" if prob >= threshold else "APPROVE",
            })

        inference_ms = round((time.time() - start) * 1000, 2)
        return jsonify({
            "total_records": len(results),
            "predictions": results,
            "batch_inference_time_ms": inference_ms,
        })

    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    load_model_from_registry()
    port = int(os.getenv("PORT", 8080))
    logger.info(f"Starting Credit Risk API on port {port}")
    app.run(host="0.0.0.0", port=port, debug=False)
