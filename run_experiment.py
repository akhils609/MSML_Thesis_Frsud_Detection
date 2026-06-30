"""
Main experiment runner for the fraud detection thesis.
Executes the full pipeline: preprocessing -> EDA -> balancing -> training -> evaluation -> comparison.

Usage:
    python run_experiment.py                  # Run full pipeline
    python run_experiment.py --step preprocess
    python run_experiment.py --step eda
    python run_experiment.py --step balance
    python run_experiment.py --step train
    python run_experiment.py --step evaluate
    python run_experiment.py --step compare
"""

import argparse
import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import load_config, setup_logging, ensure_dirs, set_random_seed
from src.data_loader import load_dataset, dataset_summary, check_data_quality
from src.preprocessing import preprocess_dataset, split_and_scale
from src.eda import run_eda
from src.balancing_smote import apply_smote
from src.balancing_gan import apply_gan
from src.balancing_ctgan import apply_ctgan
from src.train import train_pipeline
from src.evaluate import (
    evaluate_all_results,
    plot_confusion_matrices,
    plot_roc_curves,
    plot_precision_recall_curves,
)
from src.compare import comparative_analysis, statistical_comparison


def step_preprocess(config, logger):
    logger.info("=" * 60)
    logger.info("STEP 1: Data Loading and Preprocessing")
    logger.info("=" * 60)

    df = load_dataset(config)
    dataset_summary(df)
    check_data_quality(df)

    df_processed, label_encoders = preprocess_dataset(df, config)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df_processed, config)

    return X_train, X_test, y_train, y_test


def step_eda(config, logger):
    logger.info("=" * 60)
    logger.info("STEP 2: Exploratory Data Analysis")
    logger.info("=" * 60)

    df = load_dataset(config)
    run_eda(df, config)


def step_balance(X_train, y_train, config, logger):
    logger.info("=" * 60)
    logger.info("STEP 3: Applying Data Balancing Techniques")
    logger.info("=" * 60)

    datasets = {}

    # Baseline (no balancing)
    datasets["Baseline"] = (X_train, y_train)
    logger.info("Baseline (no balancing) prepared.")

    # SMOTE
    logger.info("\n--- SMOTE ---")
    X_smote, y_smote = apply_smote(X_train, y_train, config)
    datasets["SMOTE"] = (X_smote, y_smote)

    # GAN
    logger.info("\n--- GAN ---")
    X_gan, y_gan, g_losses, d_losses = apply_gan(X_train, y_train, config)
    datasets["GAN"] = (X_gan, y_gan)

    # CTGAN
    logger.info("\n--- CTGAN ---")
    X_ctgan, y_ctgan = apply_ctgan(X_train, y_train, config)
    datasets["CTGAN"] = (X_ctgan, y_ctgan)

    return datasets


def step_train(datasets, X_test, y_test, config, logger):
    logger.info("=" * 60)
    logger.info("STEP 4: Model Training")
    logger.info("=" * 60)

    all_results = train_pipeline(datasets, X_test, y_test, config)
    return all_results


def step_evaluate(all_results, y_test, config, logger):
    logger.info("=" * 60)
    logger.info("STEP 5: Model Evaluation")
    logger.info("=" * 60)

    results_df, train_df = evaluate_all_results(all_results, y_test, config)
    plot_confusion_matrices(all_results, y_test, config)
    plot_roc_curves(all_results, y_test, config)
    plot_precision_recall_curves(all_results, y_test, config)

    logger.info("\n--- Training Set Metrics ---")
    logger.info(f"\n{train_df.to_string(index=False)}")

    return results_df


def step_compare(results_df, config, logger):
    logger.info("=" * 60)
    logger.info("STEP 6: Comparative Analysis")
    logger.info("=" * 60)

    best_combinations = comparative_analysis(results_df, config)
    improvement_df = statistical_comparison(results_df, config)

    logger.info("\n" + "=" * 60)
    logger.info("EXPERIMENT COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Results saved to: {config['output']['tables_dir']}")
    logger.info(f"Figures saved to: {config['output']['figures_dir']}")
    logger.info(f"Models saved to: {config['output']['models_dir']}")

    return best_combinations


def run_full_pipeline():
    config = load_config()
    logger = setup_logging(config["output"]["logs_dir"])
    ensure_dirs(config)
    set_random_seed(config["data"]["random_state"])

    logger.info("Starting Full Experiment Pipeline")
    logger.info("=" * 60)

    # Step 1: Preprocess
    X_train, X_test, y_train, y_test = step_preprocess(config, logger)

    # Step 2: EDA
    df = load_dataset(config)
    run_eda(df, config)

    # Step 3: Balance
    datasets = step_balance(X_train, y_train, config, logger)

    # Step 4: Train
    all_results = step_train(datasets, X_test, y_test, config, logger)

    # Step 5: Evaluate
    results_df = step_evaluate(all_results, y_test, config, logger)

    # Step 6: Compare
    step_compare(results_df, config, logger)


def main():
    parser = argparse.ArgumentParser(description="Fraud Detection Experiment Runner")
    parser.add_argument(
        "--step",
        choices=["preprocess", "eda", "balance", "train", "evaluate", "compare", "all"],
        default="all",
        help="Which step to run (default: all)",
    )
    parser.add_argument(
        "--config",
        default="configs/experiment_config.yaml",
        help="Path to config file",
    )
    args = parser.parse_args()

    if args.step == "all":
        run_full_pipeline()
    else:
        config = load_config(args.config)
        logger = setup_logging(config["output"]["logs_dir"])
        ensure_dirs(config)
        set_random_seed(config["data"]["random_state"])

        if args.step == "preprocess":
            step_preprocess(config, logger)
        elif args.step == "eda":
            step_eda(config, logger)
        else:
            logger.info(f"Step '{args.step}' requires prior steps. Running full pipeline.")
            run_full_pipeline()


if __name__ == "__main__":
    main()
