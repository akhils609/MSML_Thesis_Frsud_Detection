import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
import logging
from src.utils import load_config

logger = logging.getLogger("fraud_detection")


def get_classifiers(config=None):
    if config is None:
        config = load_config()

    models_config = config["models"]

    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=models_config["logistic_regression"]["max_iter"],
            random_state=models_config["logistic_regression"]["random_state"],
            solver="lbfgs",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=models_config["random_forest"]["n_estimators"],
            max_depth=models_config["random_forest"]["max_depth"],
            random_state=models_config["random_forest"]["random_state"],
            n_jobs=models_config["random_forest"]["n_jobs"],
        ),
        "XGBoost": XGBClassifier(
            n_estimators=models_config["gradient_boosting"]["n_estimators"],
            max_depth=models_config["gradient_boosting"]["max_depth"],
            learning_rate=models_config["gradient_boosting"]["learning_rate"],
            random_state=models_config["gradient_boosting"]["random_state"],
            use_label_encoder=False,
            eval_metric="logloss",
        ),
        "Neural Network": None,  # Handled separately via PyTorch
    }

    return classifiers


class FraudDetectorNN(nn.Module):
    def __init__(self, input_dim, hidden_layers, dropout=0.3):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_layers:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


def train_neural_network(X_train, y_train, config=None):
    if config is None:
        config = load_config()

    nn_config = config["models"]["neural_network"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_dim = X_train.shape[1]
    model = FraudDetectorNN(
        input_dim=input_dim,
        hidden_layers=nn_config["hidden_layers"],
        dropout=nn_config["dropout"],
    ).to(device)

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=nn_config["learning_rate"])

    X_tensor = torch.FloatTensor(X_train.values if hasattr(X_train, "values") else X_train).to(device)
    y_tensor = torch.FloatTensor(y_train.values if hasattr(y_train, "values") else y_train).reshape(-1, 1).to(device)

    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=nn_config["batch_size"], shuffle=True)

    model.train()
    for epoch in range(nn_config["epochs"]):
        epoch_loss = 0
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            output = model(batch_X)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            avg_loss = epoch_loss / len(dataloader)
            logger.info(f"  NN Epoch [{epoch+1}/{nn_config['epochs']}] Loss: {avg_loss:.4f}")

    return model


def predict_neural_network(model, X_test):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    X_tensor = torch.FloatTensor(X_test.values if hasattr(X_test, "values") else X_test).to(device)

    with torch.no_grad():
        probabilities = model(X_tensor).cpu().numpy().flatten()

    predictions = (probabilities >= 0.5).astype(int)
    return predictions, probabilities
