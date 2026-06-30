import os
import yaml
import logging
import joblib
import numpy as np
import pandas as pd
from datetime import datetime


def load_config(config_path="configs/experiment_config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def setup_logging(log_dir="outputs/logs"):
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"experiment_{timestamp}.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ],
    )
    return logging.getLogger("fraud_detection")


def save_model(model, name, output_dir="outputs/models"):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{name}.joblib")
    joblib.dump(model, path)
    return path


def load_model(name, output_dir="outputs/models"):
    path = os.path.join(output_dir, f"{name}.joblib")
    return joblib.load(path)


def save_dataframe(df, name, output_dir="outputs/tables"):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{name}.csv")
    df.to_csv(path, index=False)
    return path


def ensure_dirs(config):
    dirs = [
        config["data"]["processed_dir"],
        config["data"]["synthetic_dir"],
        config["output"]["figures_dir"],
        config["output"]["tables_dir"],
        config["output"]["models_dir"],
        config["output"]["logs_dir"],
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def set_random_seed(seed=42):
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
