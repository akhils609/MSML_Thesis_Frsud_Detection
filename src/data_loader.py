import pandas as pd
import logging
from src.utils import load_config

logger = logging.getLogger("fraud_detection")


def load_dataset(config=None):
    if config is None:
        config = load_config()

    raw_path = config["data"]["raw_path"]
    sample_fraction = config["data"].get("sample_fraction", 1.0)

    logger.info(f"Loading dataset from: {raw_path}")
    df = pd.read_csv(raw_path)
    logger.info(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    if sample_fraction < 1.0:
        fraud = df[df["isFraud"] == 1]
        non_fraud = df[df["isFraud"] == 0].sample(
            frac=sample_fraction, random_state=config["data"]["random_state"]
        )
        df = pd.concat([fraud, non_fraud], ignore_index=True)
        logger.info(f"Sampled dataset: {df.shape[0]} rows (kept all fraud)")

    return df


def dataset_summary(df):
    summary = {
        "Total Transactions": len(df),
        "Fraudulent Transactions": df["isFraud"].sum(),
        "Legitimate Transactions": (df["isFraud"] == 0).sum(),
        "Fraud Percentage (%)": round(df["isFraud"].mean() * 100, 4),
        "Number of Features": df.shape[1],
        "Transaction Types": df["type"].nunique() if "type" in df.columns else "N/A",
    }

    logger.info("Dataset Summary:")
    for key, value in summary.items():
        logger.info(f"  {key}: {value}")

    return pd.DataFrame([summary])


def check_data_quality(df):
    quality = {
        "Missing Values": df.isnull().sum().sum(),
        "Duplicate Rows": df.duplicated().sum(),
        "Memory Usage (MB)": round(df.memory_usage(deep=True).sum() / 1e6, 2),
    }

    missing_per_col = df.isnull().sum()
    if missing_per_col.any():
        logger.warning("Columns with missing values:")
        for col in missing_per_col[missing_per_col > 0].index:
            logger.warning(f"  {col}: {missing_per_col[col]}")

    return quality
