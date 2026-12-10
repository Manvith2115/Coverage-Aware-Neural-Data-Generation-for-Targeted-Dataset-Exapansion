
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.generation.cvae import ConditionalVAE


def main():

    # Reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)

    # Load training data only
    df = pd.read_csv("data/raw/biased_train.csv")

    features = ["feature_1", "feature_2"]

    X = df[features].to_numpy(dtype=np.float32)

    # Discover cluster labels using K-Means
    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X)

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)

    # Convert cluster IDs into one-hot conditions
    conditions = np.eye(3)[labels].astype(np.float32)

    # Convert to PyTorch tensors
    X_tensor = torch.tensor(X_scaled)
    C_tensor = torch.tensor(conditions)

    dataset = TensorDataset(X_tensor, C_tensor)

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True
    )

    # Initialize CVAE
    model = ConditionalVAE(
        input_dim=2,
        condition_dim=3,
        latent_dim=8,
        hidden_dim=64
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    epochs = 300
    beta = 0.01

    print("\nStarting CVAE training...")

    for epoch in range(epochs):

        model.train()
        total_loss = 0

        for batch_x, batch_c in loader:

            batch_x = batch_x.to(device)
            batch_c = batch_c.to(device)

            optimizer.zero_grad()

            reconstructed, mu, logvar = model(
                batch_x,
                batch_c
            )

            reconstruction_loss = F.mse_loss(
                reconstructed,
                batch_x,
                reduction="sum"
            )

            kl_loss = -0.5 * torch.sum(
                1 + logvar - mu.pow(2) - logvar.exp()
            )

            loss = (
                reconstruction_loss + beta * kl_loss
            ) / len(batch_x)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if (epoch + 1) % 50 == 0:
            print(
                f"Epoch [{epoch + 1}/{epochs}], "
                f"Loss: {total_loss / len(loader):.4f}"
            )

    # Generate samples for the underrepresented cluster
    target_cluster = 2
    samples_to_generate = 425

    model.eval()

    with torch.no_grad():

        z = torch.randn(
            samples_to_generate,
            model.latent_dim,
            device=device
        )

        condition = torch.zeros(
            samples_to_generate,
            3,
            device=device
        )

        condition[:, target_cluster] = 1

        generated_scaled = model.decode(
            z,
            condition
        ).cpu().numpy()

    # Convert generated values back to original scale
    generated = scaler.inverse_transform(generated_scaled)

    generated_df = pd.DataFrame(
        generated,
        columns=features
    )

    generated_df["cluster_id"] = target_cluster

    # Save model and generated candidates
    Path("models").mkdir(exist_ok=True)
    Path("data/generated").mkdir(exist_ok=True)

    torch.save(
        model.state_dict(),
        "models/cvae_cluster2.pt"
    )

    generated_df.to_csv(
        "data/generated/cvae_cluster2.csv",
        index=False
    )

    print("\nGeneration completed!")
    print("Generated records:", len(generated_df))
    print("\nGenerated sample preview:")
    print(generated_df.head())

    print("\nGenerated data statistics:")
    print(generated_df[features].describe())


if __name__ == "__main__":
    main()
