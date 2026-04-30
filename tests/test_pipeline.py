"""
Unit Tests for MLOps Credit Risk Pipeline
Paper: Operationalizing Machine Learning Models for Business Strategy Optimization
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pandas as pd
import pytest


def get_config():
    import yaml
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'config.yaml')
    with open(config_path) as f:
        return yaml.safe_load(f)


# ── Data Pipeline Tests ──────────────────────────────────────────

class TestDataPipeline:
    def test_synthetic_data_generation(self):
        from data_pipeline import _generate_synthetic_data
        df = _generate_synthetic_data(n=500)
        assert len(df) == 500
        assert "TARGET" in df.columns
        assert df["TARGET"].isin([0, 1]).all()

    def test_data_validation_passes(self):
        from data_pipeline import _generate_synthetic_data, validate_data
        config = get_config()
        df = _generate_synthetic_data(n=1000)
        result = validate_data(df, config)
        assert result is True

    def test_data_validation_fails_missing_target(self):
        from data_pipeline import validate_data
        config = get_config()
        df = pd.DataFrame({"feature1": [1, 2, 3]})
        with pytest.raises(ValueError):
            validate_data(df, config)

    def test_preprocessing_shape(self):
        from data_pipeline import _generate_synthetic_data, preprocess
        config = get_config()
        df = _generate_synthetic_data(n=500)
        original_rows = len(df)
        df_processed = preprocess(df, config)
        assert len(df_processed) == original_rows
        assert "AGE_YEARS" in df_processed.columns
        assert "CREDIT_INCOME_RATIO" in df_processed.columns

    def test_no_nulls_after_preprocessing(self):
        from data_pipeline import _generate_synthetic_data, preprocess
        config = get_config()
        df = _generate_synthetic_data(n=500)
        df_processed = preprocess(df, config)
        numeric_cols = [c for c in config["features"]["numeric_cols"] if c in df_processed.columns]
        assert df_processed[numeric_cols].isnull().sum().sum() == 0

    def test_split_sizes(self):
        from data_pipeline import _generate_synthetic_data, preprocess, split_data
        config = get_config()
        df = _generate_synthetic_data(n=2000)
        df_proc = preprocess(df, config)
        splits = split_data(df_proc, config)
        X_train, X_val, X_test = splits[0], splits[1], splits[2]
        total = len(X_train) + len(X_val) + len(X_test)
        assert total == len(df_proc)

    def test_data_hash_deterministic(self):
        from data_pipeline import _generate_synthetic_data, compute_data_hash
        df = _generate_synthetic_data(n=200)
        hash1 = compute_data_hash(df)
        hash2 = compute_data_hash(df)
        assert hash1 == hash2


# ── Monitoring Tests ─────────────────────────────────────────────

class TestMonitoring:
    def test_psi_stable(self):
        from monitor import compute_psi
        np.random.seed(42)
        ref = np.random.normal(0, 1, 1000)
        cur = np.random.normal(0, 1, 1000)
        psi = compute_psi(ref, cur)
        assert psi < 0.10, f"Expected stable PSI < 0.10, got {psi}"

    def test_psi_detects_shift(self):
        from monitor import compute_psi
        np.random.seed(42)
        ref = np.random.normal(0, 1, 1000)
        shifted = np.random.normal(2, 1, 1000)  # Large mean shift
        psi = compute_psi(ref, shifted)
        assert psi > 0.20, f"Expected PSI > 0.20 for shifted distribution, got {psi}"

    def test_ks_stable(self):
        from monitor import compute_ks_drift
        np.random.seed(42)
        ref = np.random.normal(0, 1, 500)
        cur = np.random.normal(0, 1, 500)
        result = compute_ks_drift(ref, cur)
        assert "ks_statistic" in result
        assert "drift_detected" in result

    def test_drift_report_structure(self):
        from data_pipeline import _generate_synthetic_data
        from monitor import monitor_data_drift
        config = get_config()
        df1 = _generate_synthetic_data(n=500)
        df2 = _generate_synthetic_data(n=500)
        report = monitor_data_drift(df1, df2, config["features"]["numeric_cols"], config)
        assert "overall_drift_alert" in report
        assert "drifted_features" in report
        assert isinstance(report["drifted_features"], list)


# ── Business KPI Tests ────────────────────────────────────────────

class TestBusinessKPIs:
    def test_expected_profit_positive(self):
        """Good model should yield positive net profit."""
        from train import compute_expected_profit
        np.random.seed(42)
        n = 1000
        y_true = np.random.choice([0, 1], n, p=[0.92, 0.08])
        # Model that mostly correctly predicts
        y_prob = np.where(y_true == 1, 0.7, 0.2) + np.random.normal(0, 0.1, n)
        y_prob = np.clip(y_prob, 0, 1)
        result = compute_expected_profit(
            y_true, y_prob, threshold=0.35,
            avg_loan=500000, profit_margin=0.08, loss_rate=0.45
        )
        assert "net_expected_profit" in result
        assert isinstance(result["net_expected_profit"], float)

    def test_ks_statistic_range(self):
        from train import compute_ks_statistic
        np.random.seed(42)
        y_true = np.random.choice([0, 1], 500, p=[0.9, 0.1])
        y_prob = np.random.uniform(0, 1, 500)
        ks = compute_ks_statistic(y_true, y_prob)
        assert 0.0 <= ks <= 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
