import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from src.utils import load_config

logger = logging.getLogger("fraud_detection")


def run_eda(df, config=None):
    if config is None:
        config = load_config()

    figures_dir = config["output"]["figures_dir"]
    os.makedirs(figures_dir, exist_ok=True)

    plot_class_distribution(df, figures_dir)
    plot_transaction_types(df, figures_dir)
    plot_amount_distribution(df, figures_dir)
    plot_correlation_matrix(df, figures_dir)
    plot_fraud_by_type(df, figures_dir)
    plot_amount_boxplot(df, figures_dir)

    logger.info("EDA complete. Figures saved.")


def plot_class_distribution(df, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    counts = df["isFraud"].value_counts()
    labels = ["Legitimate", "Fraudulent"]

    axes[0].bar(labels, counts.values, color=["#2ecc71", "#e74c3c"])
    axes[0].set_title("Transaction Class Distribution (Count)")
    axes[0].set_ylabel("Number of Transactions")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + v * 0.01, f"{v:,}", ha="center", fontsize=10)

    axes[1].pie(
        counts.values,
        labels=labels,
        autopct="%1.3f%%",
        colors=["#2ecc71", "#e74c3c"],
        explode=(0, 0.1),
    )
    axes[1].set_title("Transaction Class Distribution (Percentage)")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "class_distribution.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_transaction_types(df, output_dir):
    fig, ax = plt.subplots(figsize=(10, 6))
    type_counts = df["type"].value_counts() if df["type"].dtype == "object" else df["type"].value_counts()
    type_counts.plot(kind="bar", ax=ax, color="#3498db")
    ax.set_title("Distribution of Transaction Types")
    ax.set_xlabel("Transaction Type")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "transaction_types.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_amount_distribution(df, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    fraud = df[df["isFraud"] == 1]["amount"]
    legit = df[df["isFraud"] == 0]["amount"]

    axes[0].hist(legit, bins=50, alpha=0.7, color="#2ecc71", label="Legitimate", log=True)
    axes[0].hist(fraud, bins=50, alpha=0.7, color="#e74c3c", label="Fraudulent", log=True)
    axes[0].set_title("Transaction Amount Distribution (Log Scale)")
    axes[0].set_xlabel("Amount")
    axes[0].set_ylabel("Frequency (log)")
    axes[0].legend()

    axes[1].hist(fraud, bins=50, alpha=0.8, color="#e74c3c")
    axes[1].set_title("Fraudulent Transaction Amount Distribution")
    axes[1].set_xlabel("Amount")
    axes[1].set_ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "amount_distribution.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_correlation_matrix(df, output_dir):
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", ax=ax, square=True)
    ax.set_title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "correlation_matrix.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_fraud_by_type(df, output_dir):
    if df["type"].dtype != "object":
        logger.info("Skipping fraud_by_type plot (type column already encoded)")
        return

    fraud_by_type = df.groupby("type")["isFraud"].agg(["sum", "count"])
    fraud_by_type["fraud_rate"] = fraud_by_type["sum"] / fraud_by_type["count"] * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    fraud_by_type["sum"].plot(kind="bar", ax=axes[0], color="#e74c3c")
    axes[0].set_title("Fraud Count by Transaction Type")
    axes[0].set_ylabel("Fraud Count")
    axes[0].tick_params(axis="x", rotation=45)

    fraud_by_type["fraud_rate"].plot(kind="bar", ax=axes[1], color="#f39c12")
    axes[1].set_title("Fraud Rate (%) by Transaction Type")
    axes[1].set_ylabel("Fraud Rate (%)")
    axes[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fraud_by_type.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_amount_boxplot(df, output_dir):
    fig, ax = plt.subplots(figsize=(10, 6))
    fraud_df = df[df["isFraud"] == 1]
    legit_sample = df[df["isFraud"] == 0].sample(n=min(10000, len(df[df["isFraud"] == 0])), random_state=42)

    plot_df = pd.concat([fraud_df, legit_sample])
    plot_df["Class"] = plot_df["isFraud"].map({0: "Legitimate", 1: "Fraudulent"})

    sns.boxplot(x="Class", y="amount", data=plot_df, ax=ax, palette=["#2ecc71", "#e74c3c"])
    ax.set_title("Transaction Amount by Class")
    ax.set_ylabel("Amount")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "amount_boxplot.png"), dpi=300, bbox_inches="tight")
    plt.close()
