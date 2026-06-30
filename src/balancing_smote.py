import os
import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
import logging
from src.utils import load_config

logger = logging.getLogger("fraud_detection")


def apply_smote(X_train, y_train, config=None):
    if config is None:
        config = load_config()

    smote_config = config["balancing"]["smote"]

    logger.info("Applying SMOTE...")
    logger.info(f"  Before SMOTE - Class distribution: {dict(pd.Series(y_train).value_counts())}")

    smote = SMOTE(
        sampling_strategy=smote_config["sampling_strategy"],
        k_neighbors=smote_config["k_neighbors"],
        random_state=smote_config["random_state"],
    )

    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    X_resampled = pd.DataFrame(X_resampled, columns=X_train.columns)
    y_resampled = pd.Series(y_resampled, name=y_train.name)

    logger.info(f"  After SMOTE - Class distribution: {dict(y_resampled.value_counts())}")
    logger.info(f"  Synthetic samples generated: {len(X_resampled) - len(X_train)}")

    # Save balanced dataset
    synthetic_dir = config["data"]["synthetic_dir"]
    os.makedirs(synthetic_dir, exist_ok=True)
    X_resampled.to_csv(os.path.join(synthetic_dir, "X_train_smote.csv"), index=False)
    y_resampled.to_csv(os.path.join(synthetic_dir, "y_train_smote.csv"), index=False)

    return X_resampled, y_resampled
