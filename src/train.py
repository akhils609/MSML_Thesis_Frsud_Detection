import os
import time
import pandas as pd
import numpy as np
import logging
from src.models import get_classifiers, train_neural_network, predict_neural_network
from src.utils import load_config, save_model

logger = logging.getLogger("fraud_detection")


def train_all_models(X_train, y_train, X_test, y_test, technique_name, config=None):
    if config is None:
        config = load_config()

    logger.info(f"\n{'='*60}")
    logger.info(f"Training models with balancing technique: {technique_name}")
    logger.info(f"Training set size: {X_train.shape[0]} | Features: {X_train.shape[1]}")
    logger.info(f"{'='*60}")

    classifiers = get_classifiers(config)
    results = {}

    for name, clf in classifiers.items():
        logger.info(f"\n  Training: {name} ({technique_name})")
        start_time = time.time()

        if name == "Neural Network":
            model = train_neural_network(X_train, y_train, config)
            y_pred, y_prob = predict_neural_network(model, X_test)
            y_train_pred, y_train_prob = predict_neural_network(model, X_train)
            training_time = time.time() - start_time

            results[name] = {
                "model": model,
                "y_pred": y_pred,
                "y_prob": y_prob,
                "y_train_pred": y_train_pred,
                "y_train_prob": y_train_prob,
                "training_time": training_time,
            }
        else:
            clf.fit(X_train, y_train)
            training_time = time.time() - start_time

            y_pred = clf.predict(X_test)
            y_prob = clf.predict_proba(X_test)[:, 1] if hasattr(clf, "predict_proba") else None

            y_train_pred = clf.predict(X_train)
            y_train_prob = clf.predict_proba(X_train)[:, 1] if hasattr(clf, "predict_proba") else None

            results[name] = {
                "model": clf,
                "y_pred": y_pred,
                "y_prob": y_prob,
                "y_train_pred": y_train_pred,
                "y_train_prob": y_train_prob,
                "training_time": training_time,
            }

        logger.info(f"  Completed {name} in {training_time:.2f}s")

        # Save model
        model_name = f"{technique_name}_{name.lower().replace(' ', '_')}"
        save_model(results[name]["model"], model_name, config["output"]["models_dir"])

    return results


def train_pipeline(datasets, X_test, y_test, config=None):
    """
    Train all classifiers on all balanced datasets.

    datasets: dict of {technique_name: (X_train, y_train)}
    """
    if config is None:
        config = load_config()

    all_results = {}

    for technique_name, (X_train, y_train) in datasets.items():
        results = train_all_models(X_train, y_train, X_test, y_test, technique_name, config)
        all_results[technique_name] = {"results": results, "y_train": y_train}

    return all_results
