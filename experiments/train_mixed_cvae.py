
import os
import random
import numpy as np
import pandas as pd
import torch

# from torch.utils.data import TensorDataset, DataLoader
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

from src.data.config_loader import load_config
from src.data.inspector import inspect_dataset
from src.data.preprocessor import build_preprocessor
from src.data.mixed_data_encoder import MixedTabularEncoder

from src.generation.mixed_cvae import (
    MixedTabularVAE,
    mixed_vae_loss
)

from torch.utils.data import (
    TensorDataset,
    DataLoader,
    WeightedRandomSampler
)


# ==================================================
# 1. REPRODUCIBILITY AND DEVICE
# ==================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)


# ==================================================
# 2. LOAD CONFIGURATION AND DATASET
# ==================================================

config = load_config()

dataset_path = config["dataset"]["file_path"]

df = pd.read_csv(dataset_path)

print("\nDataset loaded:", dataset_path)
print("Dataset shape:", df.shape)

if df.empty:
    raise ValueError("Training dataset is empty.")

if df.isnull().all().any():
    raise ValueError("At least one feature contains only missing values.")


# ==================================================
# 3. DETECT FEATURE TYPES
# ==================================================

feature_types = inspect_dataset(
    df,
    config["dataset"]["features"]
)

numerical_features = feature_types["numerical_features"]
categorical_features = feature_types["categorical_features"]

print("\nNumerical features:", numerical_features)
print("Categorical features:", categorical_features)


# ==================================================
# 4. SPLIT DATA BEFORE FITTING PREPROCESSORS
# ==================================================

train_indices, val_indices = train_test_split(
    np.arange(len(df)),
    test_size=0.20,
    random_state=SEED
)

train_df = df.iloc[train_indices].reset_index(drop=True)
val_df = df.iloc[val_indices].reset_index(drop=True)

print("\nTraining records:", len(train_df))
print("Validation records:", len(val_df))


# ==================================================
# 5. FIT MIXED TABULAR ENCODER ON TRAINING DATA
# ==================================================

encoder = MixedTabularEncoder(feature_types)

train_encoded = encoder.fit_transform(train_df)
val_encoded = encoder.transform(val_df)

X_num_train = train_encoded["X_num"]
X_cat_train = train_encoded["X_cat"]

X_num_val = val_encoded["X_num"]
X_cat_val = val_encoded["X_cat"]


# ==================================================
# 6. FIT PREPROCESSOR ON TRAINING DATA ONLY
# ==================================================

preprocessor = build_preprocessor(feature_types)

X_processed_train = preprocessor.fit_transform(train_df)

X_processed_val = preprocessor.transform(val_df)


# ==================================================
# 7. DISCOVER CLUSTERS USING TRAINING DATA ONLY
# ==================================================

n_clusters = config["coverage"]["n_clusters"]

if len(train_df) < n_clusters:
    raise ValueError("Not enough training records for K-Means.")

kmeans = KMeans(
    n_clusters=n_clusters,
    random_state=SEED,
    n_init=10
)

train_cluster_labels = kmeans.fit_predict(
    X_processed_train
)

val_cluster_labels = kmeans.predict(
    X_processed_val
)

print("\nTraining cluster distribution:")
print(
    pd.Series(train_cluster_labels)
    .value_counts()
    .sort_index()
)

print("\nValidation cluster distribution:")
print(
    pd.Series(val_cluster_labels)
    .value_counts()
    .sort_index()
)


# ==================================================
# 8. CREATE CONDITION VECTORS
# ==================================================

conditions_train = np.eye(
    n_clusters,
    dtype=np.float32
)[train_cluster_labels]

conditions_val = np.eye(
    n_clusters,
    dtype=np.float32
)[val_cluster_labels]


# ==================================================
# 9. CONVERT DATA INTO PYTORCH TENSORS
# ==================================================

def create_dataset(X_num, X_cat, conditions):

    return TensorDataset(
        torch.tensor(X_num, dtype=torch.float32),
        torch.tensor(X_cat, dtype=torch.long),
        torch.tensor(conditions, dtype=torch.float32)
    )


train_dataset = create_dataset(
    X_num_train,
    X_cat_train,
    conditions_train
)

val_dataset = create_dataset(
    X_num_val,
    X_cat_val,
    conditions_val
)


# ==================================================
# 10. CREATE DATA LOADERS
# ==================================================

# Calculate inverse-frequency weights.
cluster_counts = np.bincount(
    train_cluster_labels,
    minlength=n_clusters
)

class_weights = 1.0 / cluster_counts

sample_weights = class_weights[train_cluster_labels]


if np.any(cluster_counts == 0):
    raise ValueError(
        "At least one cluster has no training samples."
    )

sampler = WeightedRandomSampler(
    weights=torch.as_tensor(
        sample_weights,
        dtype=torch.double
    ),
    num_samples=len(train_dataset),
    replacement=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    sampler=sampler
)

val_loader = DataLoader(
    val_dataset,
    batch_size=128,
    shuffle=False
)

# ==================================================
# 11. INITIALIZE MIXED-TABULAR CVAE
# ==================================================

latent_dim = config["generation"]["latent_dim"]
hidden_dim = 64

model = MixedTabularVAE(
    numerical_dim=X_num_train.shape[1],
    categorical_cardinalities=encoder.categorical_cardinalities,
    condition_dim=n_clusters,
    latent_dim=latent_dim,
    hidden_dim=hidden_dim
).to(device)


# ==================================================
# 12. TRAINING CONFIGURATION
# ==================================================

learning_rate = 0.001
epochs = 100
patience = 15
beta = 0.01

# patience = 25
best_val_loss = float("inf")
epochs_without_improvement = 0

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate
)

os.makedirs("models", exist_ok=True)

checkpoint_path = "models/mixed_cvae.pt"


# ==================================================
# 13. TRAINING AND VALIDATION FUNCTIONS
# ==================================================

def run_epoch(loader, training):

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_num_loss = 0.0
    total_cat_loss = 0.0
    total_kl_loss = 0.0

    total_records = 0

    for batch_num, batch_cat, batch_condition in loader:

        batch_num = batch_num.to(device)
        batch_cat = batch_cat.to(device)
        batch_condition = batch_condition.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            (
            numerical_output,
            categorical_outputs,
            mu,
            logvar,
            prior_mu,
            prior_logvar
        ) = model(
            batch_num,
            batch_cat,
            batch_condition
        )

            loss, num_loss, cat_loss, kl_loss = mixed_vae_loss(
            batch_num,
            batch_cat,
            numerical_output,
            categorical_outputs,
            mu,
            logvar,
            prior_mu,
            prior_logvar,
            beta=beta
        )

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()

        batch_size_actual = batch_num.size(0)

        total_records += batch_size_actual

        total_loss += loss.item() * batch_size_actual
        total_num_loss += num_loss.item() * batch_size_actual
        total_cat_loss += cat_loss.item() * batch_size_actual
        total_kl_loss += kl_loss.item() * batch_size_actual

    return {
        "loss": total_loss / total_records,
        "num_loss": total_num_loss / total_records,
        "cat_loss": total_cat_loss / total_records,
        "kl_loss": total_kl_loss / total_records
    }


# ==================================================
# 14. TRAIN THE MODEL
# ==================================================

print("\n========== TRAINING MIXED CVAE ==========")

for epoch in range(epochs):

    train_metrics = run_epoch(
        train_loader,
        training=True
    )

    val_metrics = run_epoch(
        val_loader,
        training=False
    )

    current_val_loss = val_metrics["loss"]

    if current_val_loss < best_val_loss:

        best_val_loss = current_val_loss
        epochs_without_improvement = 0

        # Save the best model, not necessarily the last epoch.
        checkpoint = {
            "model_state_dict": model.state_dict(),

            "numerical_features": encoder.numerical_features,
            "categorical_features": encoder.categorical_features,

            "categorical_cardinalities": encoder.categorical_cardinalities,

            "latent_dim": latent_dim,
            "hidden_dim": hidden_dim,
            "condition_dim": n_clusters,

            "category_maps": encoder.category_maps,
            "categories": encoder.categories,

            "numerical_medians": encoder.numerical_medians,
            "missing_tokens": encoder.missing_tokens,

            "scaler_mean": (
                encoder.scaler.mean_
                if encoder.scaler is not None else None
            ),

            "scaler_scale": (
                encoder.scaler.scale_
                if encoder.scaler is not None else None
            ),

            # Save the exact fitted transformations.
            "encoder": encoder,
            "preprocessor": preprocessor,
            "kmeans": kmeans,

            "n_clusters": n_clusters,
            "seed": SEED
        }

        torch.save(
            checkpoint,
            checkpoint_path
        )

    else:
        epochs_without_improvement += 1

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch {epoch + 1:03d}/{epochs} "
            f"| Train Loss: {train_metrics['loss']:.4f} "
            f"| Validation Loss: {val_metrics['loss']:.4f} "
            f"| Numerical: {train_metrics['num_loss']:.4f} "
            f"| Categorical: {train_metrics['cat_loss']:.4f} "
            f"| KL: {train_metrics['kl_loss']:.4f}"
        )

    if epochs_without_improvement >= patience:

        print(
            f"\nEarly stopping at epoch {epoch + 1}"
        )

        break


# ==================================================
# 15. TRAINING SUMMARY
# ==================================================

print("\n========== TRAINING COMPLETE ==========")

print("Best validation loss:", round(best_val_loss, 6))
print("Checkpoint:", checkpoint_path)

print("\nModel and preprocessing objects saved successfully.")
