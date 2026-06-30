import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
import logging
import joblib
from src.utils import load_config

logger = logging.getLogger("fraud_detection")


def preprocess_dataset(df, config=None):
    if config is None:
        config = load_config()

    prep_config = config["preprocessing"]
    df = df.copy()

    # Drop specified columns
    drop_cols = [c for c in prep_config["drop_columns"] if c in df.columns]
    if drop_cols:
        df.drop(columns=drop_cols, inplace=True)
        logger.info(f"Dropped columns: {drop_cols}")

    # Handle missing values
    missing_count = df.isnull().sum().sum()
    if missing_count > 0:
        df.dropna(inplace=True)
        logger.info(f"Removed {missing_count} rows with missing values")

    # Encode categorical features
    cat_features = [c for c in prep_config["categorical_features"] if c in df.columns]
    label_encoders = {}
    for col in cat_features:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
        logger.info(f"Encoded '{col}': {list(le.classes_)}")

    # Feature engineering
    df = engineer_features(df)

    logger.info(f"Preprocessed dataset shape: {df.shape}")
    return df, label_encoders


def engineer_features(df):
    df = df.copy()

    # Balance change features
    if "oldbalanceOrg" in df.columns and "newbalanceOrig" in df.columns:
        df["balance_change_orig"] = df["newbalanceOrig"] - df["oldbalanceOrg"]

    if "oldbalanceDest" in df.columns and "newbalanceDest" in df.columns:
        df["balance_change_dest"] = df["newbalanceDest"] - df["oldbalanceDest"]

    # Error flags: transaction amount doesn't match balance change
    if all(c in df.columns for c in ["amount", "oldbalanceOrg", "newbalanceOrig"]):
        df["error_balance_orig"] = (
            df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
        ).abs()

    if all(c in df.columns for c in ["amount", "oldbalanceDest", "newbalanceDest"]):
        df["error_balance_dest"] = (
            df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
        ).abs()

    logger.info("Engineered features: balance_change_orig, balance_change_dest, error_balance_orig, error_balance_dest")
    return df


def split_and_scale(df, config=None):
    if config is None:
        config = load_config()

    target = config["preprocessing"]["target_column"]
    test_size = config["data"]["test_size"]
    random_state = config["data"]["random_state"]
    scaling_method = config["preprocessing"]["scaling_method"]

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    logger.info(f"Train set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")
    logger.info(f"Train fraud ratio: {y_train.mean():.4f} | Test fraud ratio: {y_test.mean():.4f}")

    # Scale features
    if scaling_method == "standard":
        scaler = StandardScaler()
    else:
        scaler = MinMaxScaler()

    feature_names = X_train.columns.tolist()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=feature_names, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=feature_names, index=X_test.index
    )

    # Save scaler and processed data
    processed_dir = config["data"]["processed_dir"]
    os.makedirs(processed_dir, exist_ok=True)

    joblib.dump(scaler, os.path.join(processed_dir, "scaler.joblib"))
    X_train_scaled.to_csv(os.path.join(processed_dir, "X_train.csv"), index=False)
    X_test_scaled.to_csv(os.path.join(processed_dir, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(processed_dir, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(processed_dir, "y_test.csv"), index=False)

    logger.info(f"Saved processed data to: {processed_dir}")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
