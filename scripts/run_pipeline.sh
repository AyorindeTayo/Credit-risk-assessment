#!/bin/bash
# ============================================================
# Full MLOps Pipeline Execution Script
# Paper: Operationalizing Machine Learning Models for Business Strategy Optimization
# ============================================================

set -e  # Exit on any error

echo "======================================================"
echo " MLOps Credit Risk Pipeline"
echo " Starting at: $(date)"
echo "======================================================"

# Step 1: Data Pipeline
echo ""
echo "[1/4] Running Data Pipeline..."
python src/data_pipeline.py
echo "✓ Data pipeline complete."

# Step 2: Model Training
echo ""
echo "[2/4] Training Model with MLflow Tracking..."
python src/train.py
echo "✓ Model training complete."

# Step 3: Evaluation
echo ""
echo "[3/4] Evaluating Model..."
python src/evaluate.py
echo "✓ Evaluation complete."

# Step 4: Monitoring Check
echo ""
echo "[4/4] Running Monitoring Pipeline..."
python src/monitor.py
echo "✓ Monitoring complete."

echo ""
echo "======================================================"
echo " Pipeline complete at: $(date)"
echo " Check MLflow UI at http://localhost:5000"
echo "======================================================"
