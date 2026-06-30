import os
import numpy as np
import pandas as pd
import logging
from src.utils import load_config

logger = logging.getLogger("fraud_detection")


def apply_ctgan(X_train, y_train, config=None):
    if config is None:
        config = load_config()

    ctgan_config = config["balancing"]["ctgan"]

    logger.info("Applying CTGAN-based oversampling...")
    logger.info(f"  Before CTGAN - Class distribution: {dict(pd.Series(y_train).value_counts())}")

    # Extract fraud samples
    fraud_mask = y_train == 1
    X_fraud = X_train[fraud_mask].copy()
    n_legit = (y_train == 0).sum()
    n_fraud = fraud_mask.sum()
    n_synthetic_needed = n_legit - n_fraud

    logger.info(f"  Training CTGAN on {n_fraud} fraud samples...")
    logger.info(f"  Need to generate {n_synthetic_needed} synthetic fraud samples")

    try:
        from ctgan import CTGAN

        # Prepare training data for CTGAN
        train_data = X_fraud.copy()

        # Initialize and train CTGAN
        ctgan_model = CTGAN(
            epochs=ctgan_config["epochs"],
            batch_size=ctgan_config["batch_size"],
            generator_dim=tuple(ctgan_config["generator_dim"]),
            discriminator_dim=tuple(ctgan_config["discriminator_dim"]),
        )

        logger.info("  Fitting CTGAN model...")
        ctgan_model.fit(train_data)

        # Generate synthetic samples
        logger.info(f"  Generating {n_synthetic_needed} synthetic samples...")
        synthetic_df = ctgan_model.sample(n_synthetic_needed)
        synthetic_df.columns = X_train.columns

    except ImportError:
        logger.warning("CTGAN library not installed. Using fallback implementation.")
        synthetic_df = _ctgan_fallback(X_fraud, n_synthetic_needed, X_train.columns)

    synthetic_labels = pd.Series(np.ones(n_synthetic_needed, dtype=int), name=y_train.name)

    # Combine
    X_resampled = pd.concat([X_train, synthetic_df], ignore_index=True)
    y_resampled = pd.concat([y_train.reset_index(drop=True), synthetic_labels], ignore_index=True)

    logger.info(f"  After CTGAN - Class distribution: {dict(y_resampled.value_counts())}")

    # Save
    synthetic_dir = config["data"]["synthetic_dir"]
    os.makedirs(synthetic_dir, exist_ok=True)
    X_resampled.to_csv(os.path.join(synthetic_dir, "X_train_ctgan.csv"), index=False)
    y_resampled.to_csv(os.path.join(synthetic_dir, "y_train_ctgan.csv"), index=False)

    return X_resampled, y_resampled


def _ctgan_fallback(X_fraud, n_samples, columns):
    """Fallback using noise-based augmentation if CTGAN is unavailable."""
    logger.warning("Using noise-based fallback instead of CTGAN")
    synthetic_data = []
    n_fraud = len(X_fraud)
    fraud_values = X_fraud.values

    for _ in range(n_samples):
        idx = np.random.randint(0, n_fraud)
        sample = fraud_values[idx].copy()
        noise = np.random.normal(0, 0.1, size=sample.shape)
        synthetic_data.append(sample + noise)

    return pd.DataFrame(synthetic_data, columns=columns)
