"""
Data Pipeline Module
====================
Handles data ingestion, validation, preprocessing, and versioning
for the MLOps Credit Risk pipeline.

Paper: Operationalizing Machine Learning Models for Business Strategy Optimization
"""

import os
import hashlib
import logging
import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load pipeline configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def compute_data_hash(df: pd.DataFrame) -> str:
    """Compute a reproducibility hash for the dataset (data versioning)."""
    data_bytes = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    return hashlib.md5(data_bytes).hexdigest()


def load_data(config: dict) -> pd.DataFrame:
    """
    Load raw data from configured path.
    Supports Home Credit Default Risk (Kaggle) dataset.
    """
    raw_path = config["data"]["raw_path"]
    if not os.path.exists(raw_path):
        logger.warning(
            f"Dataset not found at {raw_path}. "
            "Download from: https://www.kaggle.com/c/home-credit-default-risk/data\n"
            "Generating synthetic demo data for pipeline testing..."
        )
        return _generate_synthetic_data(n=10000)

    logger.info(f"Loading data from {raw_path}")
    df = pd.read_csv(raw_path)
    logger.info(f"Loaded {len(df):,} records with {df.shape[1]} features.")
    return df


def _generate_synthetic_data(n: int = 10000) -> pd.DataFrame:
    """
    Generate synthetic credit data mirroring Home Credit schema.
    Used for pipeline testing when Kaggle data is unavailable.
    """
    np.random.seed(42)
    df = pd.DataFrame({
        "SK_ID_CURR": range(100001, 100001 + n),
        "TARGET": np.random.choice([0, 1], size=n, p=[0.92, 0.08]),
        "AMT_INCOME_TOTAL": np.random.lognormal(11.5, 0.6, n),
        "AMT_CREDIT": np.random.lognormal(13.0, 0.7, n),
        "AMT_ANNUITY": np.random.lognormal(10.5, 0.5, n),
        "AMT_GOODS_PRICE": np.random.lognormal(12.8, 0.7, n),
        "DAYS_BIRTH": np.random.randint(-25000, -6000, n),
        "DAYS_EMPLOYED": np.random.randint(-15000, 365, n),
        "EXT_SOURCE_1": np.random.beta(2, 5, n),
        "EXT_SOURCE_2": np.random.beta(3, 4, n),
        "EXT_SOURCE_3": np.random.beta(2, 5, n),
        "DAYS_ID_PUBLISH": np.random.randint(-7000, -100, n),
        "CODE_GENDER": np.random.choice(["M", "F"], n),
        "FLAG_OWN_CAR": np.random.choice(["Y", "N"], n),
        "FLAG_OWN_REALTY": np.random.choice(["Y", "N"], n),
        "NAME_INCOME_TYPE": np.random.choice(
            ["Working", "Commercial associate", "Pensioner", "State servant"], n
        ),
        "NAME_EDUCATION_TYPE": np.random.choice(
            ["Secondary / secondary special", "Higher education", "Incomplete higher",
             "Lower secondary"], n
        ),
        "NAME_FAMILY_STATUS": np.random.choice(
            ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"], n
        ),
    })
    # Inject some NaN values to simulate real data
    for col in ["EXT_SOURCE_1", "EXT_SOURCE_3", "AMT_GOODS_PRICE"]:
        mask = np.random.rand(n) < 0.15
        df.loc[mask, col] = np.nan
    logger.info(f"Generated {n:,} synthetic records for pipeline testing.")
    return df


def validate_data(df: pd.DataFrame, config: dict) -> bool:
    """
    Validate dataset schema, target distribution, and key statistics.
    Raises ValueError if critical issues found.
    """
    target_col = config["data"]["target_column"]
    numeric_cols = config["features"]["numeric_cols"]
    cat_cols = config["features"]["categorical_cols"]

    # Check target column exists
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    # Check feature presence
    missing_num = [c for c in numeric_cols if c not in df.columns]
    missing_cat = [c for c in cat_cols if c not in df.columns]
    if missing_num or missing_cat:
        logger.warning(f"Missing numeric cols: {missing_num}, Missing cat cols: {missing_cat}")

    # Class distribution check
    target_dist = df[target_col].value_counts(normalize=True)
    default_rate = target_dist.get(1, 0)
    logger.info(f"Class distribution — Default rate: {default_rate:.2%}")
    if default_rate < 0.01 or default_rate > 0.5:
        logger.warning(f"Unusual default rate detected: {default_rate:.2%}")

    logger.info("Data validation passed.")
    return True


def preprocess(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Full preprocessing pipeline:
    - Impute missing values
    - Encode categoricals
    - Engineer derived features
    - Handle outliers
    """
    numeric_cols = [c for c in config["features"]["numeric_cols"] if c in df.columns]
    cat_cols = [c for c in config["features"]["categorical_cols"] if c in df.columns]

    df = df.copy()

    # 1. Impute numeric missing values with median
    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.debug(f"Imputed {col} with median={median_val:.2f}")

    # 2. Encode categorical columns
    le = LabelEncoder()
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")
            df[col] = le.fit_transform(df[col].astype(str))

    # 3. Feature engineering: age, employment ratio, credit-to-income
    if "DAYS_BIRTH" in df.columns:
        df["AGE_YEARS"] = (-df["DAYS_BIRTH"] / 365).round(1)
    if "DAYS_EMPLOYED" in df.columns:
        df["EMPLOYMENT_YEARS"] = (-df["DAYS_EMPLOYED"] / 365).clip(lower=0).round(1)
    if "AMT_CREDIT" in df.columns and "AMT_INCOME_TOTAL" in df.columns:
        df["CREDIT_INCOME_RATIO"] = (
            df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + 1)
        ).round(4)
    if "AMT_ANNUITY" in df.columns and "AMT_INCOME_TOTAL" in df.columns:
        df["ANNUITY_INCOME_RATIO"] = (
            df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + 1)
        ).round(4)
    if "EXT_SOURCE_1" in df.columns and "EXT_SOURCE_2" in df.columns:
        df["EXT_SOURCE_MEAN"] = df[
            [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if c in df.columns]
        ].mean(axis=1).round(4)

    logger.info(f"Preprocessing complete. Final shape: {df.shape}")
    return df


def split_data(df: pd.DataFrame, config: dict):
    """
    Split into train, validation, and test sets.
    Returns: X_train, X_val, X_test, y_train, y_val, y_test
    """
    target_col = config["data"]["target_column"]
    exclude_cols = [target_col, "SK_ID_CURR"]
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    X = df[feature_cols]
    y = df[target_col]

    test_size = config["data"]["test_size"]
    val_size = config["data"]["val_size"]
    random_state = config["data"]["random_state"]

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    val_fraction = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=val_fraction, stratify=y_train_val, random_state=random_state
    )

    logger.info(
        f"Split — Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def run_data_pipeline(config_path: str = "configs/config.yaml"):
    """
    Orchestrate the complete data pipeline stage.
    Returns processed splits and data version hash.
    """
    config = load_config(config_path)
    df_raw = load_data(config)

    # Data versioning
    data_hash = compute_data_hash(df_raw)
    logger.info(f"Data version hash: {data_hash}")

    validate_data(df_raw, config)
    df_processed = preprocess(df_raw, config)

    # Save processed data
    processed_path = Path(config["data"]["processed_path"])
    processed_path.mkdir(parents=True, exist_ok=True)
    df_processed.to_csv(processed_path / "processed_data.csv", index=False)
    logger.info(f"Saved processed data to {processed_path / 'processed_data.csv'}")

    splits = split_data(df_processed, config)
    return splits, data_hash, config


if __name__ == "__main__":
    splits, data_hash, config = run_data_pipeline()
    X_train, X_val, X_test, y_train, y_val, y_test = splits
    print(f"\nData pipeline complete.")
    print(f"Training set  : {X_train.shape}")
    print(f"Validation set: {X_val.shape}")
    print(f"Test set      : {X_test.shape}")
    print(f"Data hash     : {data_hash}")
