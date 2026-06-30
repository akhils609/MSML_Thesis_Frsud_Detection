import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)
import logging
from src.utils import load_config, save_dataframe

logger = logging.getLogger("fraud_detection")


def compute_metrics(y_true, y_pred, y_prob=None):
    metrics = {
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
    }

    if y_prob is not None:
        metrics["ROC-AUC"] = roc_auc_score(y_true, y_prob)
        metrics["PR-AUC"] = average_precision_score(y_true, y_prob)

    return metrics


def evaluate_all_results(all_results, y_test, config=None):
    if config is None:
        config = load_config()

    evaluation_records = []
    train_records = []

    for technique_name, technique_data in all_results.items():
        model_results = technique_data["results"]
        y_train = technique_data["y_train"]

        for model_name, result in model_results.items():
            # Test set metrics
            metrics = compute_metrics(y_test, result["y_pred"], result["y_prob"])
            metrics["Technique"] = technique_name
            metrics["Model"] = model_name
            metrics["Training Time (s)"] = round(result["training_time"], 2)
            evaluation_records.append(metrics)

            # Training set metrics
            train_metrics = compute_metrics(y_train, result["y_train_pred"], result["y_train_prob"])
            train_metrics["Technique"] = technique_name
            train_metrics["Model"] = model_name
            train_metrics["Training Time (s)"] = round(result["training_time"], 2)
            train_records.append(train_metrics)

            logger.info(
                f"  {technique_name} | {model_name}: "
                f"P={metrics['Precision']:.4f} R={metrics['Recall']:.4f} "
                f"F1={metrics['F1-Score']:.4f} AUC={metrics.get('ROC-AUC', 'N/A')}"
            )

    cols_order = ["Technique", "Model", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC", "Training Time (s)"]

    results_df = pd.DataFrame(evaluation_records)
    results_df = results_df[[c for c in cols_order if c in results_df.columns]]

    train_df = pd.DataFrame(train_records)
    train_df = train_df[[c for c in cols_order if c in train_df.columns]]

    # Save results tables
    save_dataframe(results_df, "evaluation_results", config["output"]["tables_dir"])
    save_dataframe(train_df, "training_set_metrics", config["output"]["tables_dir"])
    logger.info(f"\nResults saved to {config['output']['tables_dir']}/evaluation_results.csv")
    logger.info(f"Training metrics saved to {config['output']['tables_dir']}/training_set_metrics.csv")

    return results_df, train_df


def plot_confusion_matrices(all_results, y_test, config=None):
    if config is None:
        config = load_config()

    figures_dir = config["output"]["figures_dir"]
    os.makedirs(figures_dir, exist_ok=True)

    for technique_name, technique_data in all_results.items():
        model_results = technique_data["results"]
        n_models = len(model_results)
        fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
        if n_models == 1:
            axes = [axes]

        for idx, (model_name, result) in enumerate(model_results.items()):
            cm = confusion_matrix(y_test, result["y_pred"])
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues", ax=axes[idx],
                xticklabels=["Legitimate", "Fraud"],
                yticklabels=["Legitimate", "Fraud"],
            )
            axes[idx].set_title(f"{model_name}")
            axes[idx].set_xlabel("Predicted")
            axes[idx].set_ylabel("Actual")

        plt.suptitle(f"Confusion Matrices - {technique_name}", fontsize=14)
        plt.tight_layout()
        plt.savefig(
            os.path.join(figures_dir, f"confusion_matrix_{technique_name.lower().replace(' ', '_')}.png"),
            dpi=300, bbox_inches="tight",
        )
        plt.close()


def plot_roc_curves(all_results, y_test, config=None):
    if config is None:
        config = load_config()

    figures_dir = config["output"]["figures_dir"]

    # One plot per technique
    for technique_name, technique_data in all_results.items():
        model_results = technique_data["results"]
        fig, ax = plt.subplots(figsize=(8, 6))

        for model_name, result in model_results.items():
            if result["y_prob"] is not None:
                fpr, tpr, _ = roc_curve(y_test, result["y_prob"])
                auc = roc_auc_score(y_test, result["y_prob"])
                ax.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.4f})")

        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curves - {technique_name}")
        ax.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(
            os.path.join(figures_dir, f"roc_curves_{technique_name.lower().replace(' ', '_')}.png"),
            dpi=300, bbox_inches="tight",
        )
        plt.close()

    # Combined ROC curves - best model per technique
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12"]

    for idx, (technique_name, technique_data) in enumerate(all_results.items()):
        model_results = technique_data["results"]
        best_auc = -1
        best_model = None
        for model_name, result in model_results.items():
            if result["y_prob"] is not None:
                auc = roc_auc_score(y_test, result["y_prob"])
                if auc > best_auc:
                    best_auc = auc
                    best_model = (model_name, result)

        if best_model:
            model_name, result = best_model
            fpr, tpr, _ = roc_curve(y_test, result["y_prob"])
            ax.plot(fpr, tpr, color=colors[idx % len(colors)],
                    label=f"{technique_name} - {model_name} (AUC={best_auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves - Best Model per Technique")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "roc_curves_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_precision_recall_curves(all_results, y_test, config=None):
    if config is None:
        config = load_config()

    figures_dir = config["output"]["figures_dir"]

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12"]

    for idx, (technique_name, technique_data) in enumerate(all_results.items()):
        model_results = technique_data["results"]
        best_pr_auc = -1
        best_model = None
        for model_name, result in model_results.items():
            if result["y_prob"] is not None:
                pr_auc = average_precision_score(y_test, result["y_prob"])
                if pr_auc > best_pr_auc:
                    best_pr_auc = pr_auc
                    best_model = (model_name, result)

        if best_model:
            model_name, result = best_model
            precision_vals, recall_vals, _ = precision_recall_curve(y_test, result["y_prob"])
            ax.plot(recall_vals, precision_vals, color=colors[idx % len(colors)],
                    label=f"{technique_name} - {model_name} (PR-AUC={best_pr_auc:.4f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves - Best Model per Technique")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "precision_recall_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()
