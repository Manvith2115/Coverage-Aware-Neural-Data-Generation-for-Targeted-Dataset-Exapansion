
import os
import torch
import yaml
import pandas as pd

from src.coverage.sample_allocator import allocate_from_reference
from src.data.config_loader import load_config


# ==================================================
# 1. LOAD CONFIGURATION
# ==================================================

config = load_config()

train_path = config["dataset"]["file_path"]
reference_path = config["dataset"]["reference_file_path"]

print("Training path:", train_path)
print("Reference path:", reference_path)


# ==================================================
# 2. LOAD EXACT TRAINED CHECKPOINT
# ==================================================

checkpoint = torch.load(
    "models/mixed_cvae.pt",
    map_location="cpu",
    weights_only=False
)

preprocessor = checkpoint["preprocessor"]
kmeans = checkpoint["kmeans"]
n_clusters = checkpoint["n_clusters"]


# ==================================================
# 3. LOAD TRAINING AND CALIBRATION DATA
# ==================================================

train_df = pd.read_csv(train_path)
reference_df = pd.read_csv(reference_path)

print("\nTraining dataset:", train_df.shape)
print("Calibration reference dataset:", reference_df.shape)

if len(reference_df) != 2250:
    raise ValueError(
        f"Expected 2250 calibration records, "
        f"but loaded {len(reference_df)}. "
        "Check reference_file_path in config.yaml."
    )


# ==================================================
# 4. PREDICT CLUSTERS USING SAVED KMEANS
# ==================================================

X_train = preprocessor.transform(train_df)
X_reference = preprocessor.transform(reference_df)

train_labels = kmeans.predict(X_train)
reference_labels = kmeans.predict(X_reference)

print("\nTraining cluster counts:")
print(pd.Series(train_labels).value_counts().sort_index())

print("\nCalibration reference cluster counts:")
print(pd.Series(reference_labels).value_counts().sort_index())


# ==================================================
# 5. CALCULATE NEW ALLOCATION
# ==================================================

allocation = allocate_from_reference(
    train_labels=train_labels,
    reference_labels=reference_labels,
    n_clusters=n_clusters
)

allocation = (
    allocation
    .sort_values("cluster_id")
    .reset_index(drop=True)
)

print("\n========== NEW CALIBRATION ALLOCATION ==========")
print(allocation.to_string(index=False))

total_samples = int(
    allocation["additional_samples"].sum()
)

print("\nTotal additional samples:", total_samples)


# ==================================================
# 6. SAVE ALLOCATION
# ==================================================

os.makedirs("data/evaluation", exist_ok=True)

allocation.to_csv(
    "data/evaluation/sample_allocation.csv",
    index=False
)

print("\nNew allocation saved successfully.")
