import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from src.utils import load_config, save_dataframe

logger = logging.getLogger("fraud_detection")


def comparative_analysis(results_df, config=None):
    if config is None:
        config = load_config()

    figures_dir = config["output"]["figures_dir"]
    tables_dir = config["output"]["tables_dir"]
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    plot_metrics_comparison(results_df, figures_dir)
    plot_technique_comparison(results_df, figures_dir)
    plot_heatmap(results_df, figures_dir)
    generate_summary_tables(results_df, tables_dir)
    best_combinations = find_best_combinations(results_df, tables_dir)

    logger.info("\nComparative analysis complete.")
    return best_combinations


def plot_metrics_comparison(results_df, output_dir):
    metrics = ["Precision", "Recall", "F1-Score", "ROC-AUC"]
    available_metrics = [m for m in metrics if m in results_df.columns]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for idx, metric in enumerate(available_metrics):
        ax = axes[idx]
        pivot = results_df.pivot(index="Model", columns="Technique", values=metric)
        pivot.plot(kind="bar", ax=ax, width=0.7)
        ax.set_title(f"{metric} Comparison")
        ax.set_ylabel(metric)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=45)
        ax.legend(title="Technique", bbox_to_anchor=(1.05, 1), loc="upper left")
        ax.set_ylim(0, 1.05)

    plt.suptitle("Performance Metrics Comparison Across Techniques", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "metrics_comparison_grouped.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_technique_comparison(results_df, output_dir):
    metrics = ["Precision", "Recall", "F1-Score", "ROC-AUC"]
    available_metrics = [m for m in metrics if m in results_df.columns]

    fig, axes = plt.subplots(1, len(available_metrics), figsize=(5 * len(available_metrics), 6))
    if len(available_metrics) == 1:
        axes = [axes]

    for idx, metric in enumerate(available_metrics):
        ax = axes[idx]
        sns.boxplot(data=results_df, x="Technique", y=metric, ax=ax, palette="Set2")
        ax.set_title(f"{metric} by Technique")
        ax.tick_params(axis="x", rotation=45)
        ax.set_ylim(0, 1.05)

    plt.suptitle("Distribution of Metrics by Balancing Technique", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "technique_boxplot.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_heatmap(results_df, output_dir):
    metrics = ["Precision", "Recall", "F1-Score", "ROC-AUC"]
    available_metrics = [m for m in metrics if m in results_df.columns]

    results_df["Label"] = results_df["Technique"] + "\n" + results_df["Model"]
    pivot = results_df.pivot_table(index="Label", values=available_metrics)

    fig, ax = plt.subplots(figsize=(10, max(8, len(pivot) * 0.6)))
    sns.heatmap(pivot, annot=True, fmt=".4f", cmap="YlOrRd", ax=ax, linewidths=0.5)
    ax.set_title("Performance Heatmap (All Combinations)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "performance_heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Clean up temp column
    results_df.drop(columns=["Label"], inplace=True, errors="ignore")


def generate_summary_tables(results_df, output_dir):
    # Average metrics per technique
    technique_summary = results_df.groupby("Technique").agg({
        "Precision": "mean",
        "Recall": "mean",
        "F1-Score": "mean",
        "ROC-AUC": "mean",
        "Training Time (s)": "sum",
    }).round(4)

    save_dataframe(technique_summary.reset_index(), "summary_by_technique", output_dir)

    # Average metrics per model
    model_summary = results_df.groupby("Model").agg({
        "Precision": "mean",
        "Recall": "mean",
        "F1-Score": "mean",
        "ROC-AUC": "mean",
        "Training Time (s)": "mean",
    }).round(4)

    save_dataframe(model_summary.reset_index(), "summary_by_model", output_dir)

    logger.info("\nSummary by Technique:")
    logger.info(f"\n{technique_summary.to_string()}")
    logger.info("\nSummary by Model:")
    logger.info(f"\n{model_summary.to_string()}")


def find_best_combinations(results_df, output_dir):
    metrics = ["Precision", "Recall", "F1-Score", "ROC-AUC"]
    best = {}

    for metric in metrics:
        if metric in results_df.columns:
            idx = results_df[metric].idxmax()
            row = results_df.loc[idx]
            best[metric] = {
                "Technique": row["Technique"],
                "Model": row["Model"],
                "Score": row[metric],
            }
            logger.info(
                f"  Best {metric}: {row['Technique']} + {row['Model']} = {row[metric]:.4f}"
            )

    best_df = pd.DataFrame(best).T
    best_df.index.name = "Metric"
    save_dataframe(best_df.reset_index(), "best_combinations", output_dir)

    return best_df


def statistical_comparison(results_df, config=None):
    """Compute improvement percentages of each technique over baseline."""
    if config is None:
        config = load_config()

    tables_dir = config["output"]["tables_dir"]
    baseline = results_df[results_df["Technique"] == "Baseline"]

    if baseline.empty:
        logger.warning("No baseline results found for comparison")
        return None

    improvements = []
    for technique in results_df["Technique"].unique():
        if technique == "Baseline":
            continue
        tech_results = results_df[results_df["Technique"] == technique]
        for model in tech_results["Model"].unique():
            tech_row = tech_results[tech_results["Model"] == model].iloc[0]
            base_row = baseline[baseline["Model"] == model]
            if base_row.empty:
                continue
            base_row = base_row.iloc[0]

            for metric in ["Precision", "Recall", "F1-Score", "ROC-AUC"]:
                if metric in tech_row and metric in base_row:
                    base_val = base_row[metric]
                    tech_val = tech_row[metric]
                    if base_val > 0:
                        improvement = ((tech_val - base_val) / base_val) * 100
                    else:
                        improvement = np.inf if tech_val > 0 else 0
                    improvements.append({
                        "Technique": technique,
                        "Model": model,
                        "Metric": metric,
                        "Baseline": round(base_val, 4),
                        "Technique Score": round(tech_val, 4),
                        "Improvement (%)": round(improvement, 2),
                    })

    improvement_df = pd.DataFrame(improvements)
    save_dataframe(improvement_df, "improvement_over_baseline", tables_dir)
    logger.info(f"\nImprovement analysis saved to {tables_dir}/improvement_over_baseline.csv")

    return improvement_df
