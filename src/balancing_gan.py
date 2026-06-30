import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import logging
from src.utils import load_config

logger = logging.getLogger("fraud_detection")


class Generator(nn.Module):
    def __init__(self, latent_dim, output_dim, hidden_layers):
        super().__init__()
        layers = []
        prev_dim = latent_dim
        for h_dim in hidden_layers:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(nn.Tanh())
        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)


class Discriminator(nn.Module):
    def __init__(self, input_dim, hidden_layers):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_layers:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.3),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


def train_gan(X_fraud, config=None):
    if config is None:
        config = load_config()

    gan_config = config["balancing"]["gan"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training GAN on device: {device}")

    n_features = X_fraud.shape[1]
    latent_dim = gan_config["latent_dim"]
    epochs = gan_config["epochs"]
    batch_size = gan_config["batch_size"]
    lr = gan_config["learning_rate"]

    generator = Generator(latent_dim, n_features, gan_config["generator_layers"]).to(device)
    discriminator = Discriminator(n_features, gan_config["discriminator_layers"]).to(device)

    criterion = nn.BCELoss()
    opt_g = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

    real_data = torch.FloatTensor(X_fraud.values if isinstance(X_fraud, pd.DataFrame) else X_fraud).to(device)
    dataset = TensorDataset(real_data)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    g_losses = []
    d_losses = []

    for epoch in range(epochs):
        epoch_g_loss = 0
        epoch_d_loss = 0
        n_batches = 0

        for (batch_real,) in dataloader:
            batch_size_actual = batch_real.size(0)

            # Train Discriminator
            real_labels = torch.ones(batch_size_actual, 1).to(device)
            fake_labels = torch.zeros(batch_size_actual, 1).to(device)

            opt_d.zero_grad()
            output_real = discriminator(batch_real)
            loss_real = criterion(output_real, real_labels)

            z = torch.randn(batch_size_actual, latent_dim).to(device)
            fake_data = generator(z)
            output_fake = discriminator(fake_data.detach())
            loss_fake = criterion(output_fake, fake_labels)

            d_loss = loss_real + loss_fake
            d_loss.backward()
            opt_d.step()

            # Train Generator
            opt_g.zero_grad()
            z = torch.randn(batch_size_actual, latent_dim).to(device)
            fake_data = generator(z)
            output_fake = discriminator(fake_data)
            g_loss = criterion(output_fake, real_labels)
            g_loss.backward()
            opt_g.step()

            epoch_g_loss += g_loss.item()
            epoch_d_loss += d_loss.item()
            n_batches += 1

        g_losses.append(epoch_g_loss / max(n_batches, 1))
        d_losses.append(epoch_d_loss / max(n_batches, 1))

        if (epoch + 1) % 50 == 0:
            logger.info(
                f"  GAN Epoch [{epoch+1}/{epochs}] "
                f"D_loss: {d_losses[-1]:.4f} G_loss: {g_losses[-1]:.4f}"
            )

    return generator, g_losses, d_losses


def generate_synthetic_samples(generator, n_samples, n_features, latent_dim, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    generator.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, latent_dim).to(device)
        synthetic_data = generator(z).cpu().numpy()

    return synthetic_data


def apply_gan(X_train, y_train, config=None):
    if config is None:
        config = load_config()

    gan_config = config["balancing"]["gan"]

    logger.info("Applying GAN-based oversampling...")
    logger.info(f"  Before GAN - Class distribution: {dict(pd.Series(y_train).value_counts())}")

    # Extract fraud samples for training the GAN
    fraud_mask = y_train == 1
    X_fraud = X_train[fraud_mask]
    n_legit = (y_train == 0).sum()
    n_fraud = fraud_mask.sum()
    n_synthetic_needed = n_legit - n_fraud

    logger.info(f"  Training GAN on {n_fraud} fraud samples...")
    logger.info(f"  Need to generate {n_synthetic_needed} synthetic fraud samples")

    # Train GAN
    generator, g_losses, d_losses = train_gan(X_fraud, config)

    # Generate synthetic samples
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    synthetic_fraud = generate_synthetic_samples(
        generator, n_synthetic_needed, X_train.shape[1], gan_config["latent_dim"], device
    )

    synthetic_df = pd.DataFrame(synthetic_fraud, columns=X_train.columns)
    synthetic_labels = pd.Series(np.ones(n_synthetic_needed, dtype=int), name=y_train.name)

    # Combine original + synthetic
    X_resampled = pd.concat([X_train, synthetic_df], ignore_index=True)
    y_resampled = pd.concat([y_train.reset_index(drop=True), synthetic_labels], ignore_index=True)

    logger.info(f"  After GAN - Class distribution: {dict(y_resampled.value_counts())}")

    # Save
    synthetic_dir = config["data"]["synthetic_dir"]
    os.makedirs(synthetic_dir, exist_ok=True)
    X_resampled.to_csv(os.path.join(synthetic_dir, "X_train_gan.csv"), index=False)
    y_resampled.to_csv(os.path.join(synthetic_dir, "y_train_gan.csv"), index=False)

    # Save GAN model
    models_dir = config["output"]["models_dir"]
    os.makedirs(models_dir, exist_ok=True)
    torch.save(generator.state_dict(), os.path.join(models_dir, "gan_generator.pth"))

    # Save training losses
    losses_df = pd.DataFrame({"epoch": range(1, len(g_losses) + 1), "g_loss": g_losses, "d_loss": d_losses})
    losses_df.to_csv(os.path.join(synthetic_dir, "gan_training_losses.csv"), index=False)

    return X_resampled, y_resampled, g_losses, d_losses
