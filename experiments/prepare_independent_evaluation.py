
import os
import yaml
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


# Load reference data
reference = pd.read_csv(
    "data/evaluation/reference_mixed_features.csv"
)

labels_df = pd.read_csv(
    "data/evaluation/reference_ground_truth_labels.csv"
)

# Extract ground-truth labels
labels_df = labels_df.loc[
    :,
    ~labels_df.columns.astype(str).str.startswith("Unnamed")
]

if len(labels_df.columns) == 1:
    labels = labels_df.iloc[:, 0].to_numpy()
else:
    candidates = [
        c for c in labels_df.columns
        if any(
            word in str(c).lower()
            for word in ["label", "region", "target", "class"]
        )
    ]

    if len(candidates) != 1:
        raise ValueError(
            f"Cannot identify reference label column: {list(labels_df.columns)}"
        )

    labels = labels_df[candidates[0]].to_numpy()

if len(reference) != len(labels):
    raise ValueError("Reference feature and label counts do not match.")

# 75% calibration, 25% untouched test
cal_indices, test_indices = train_test_split(
    np.arange(len(reference)),
    test_size=0.25,
    random_state=42,
    stratify=labels
)

calibration_features = reference.iloc[cal_indices].reset_index(drop=True)
test_features = reference.iloc[test_indices].reset_index(drop=True)

calibration_labels = labels[cal_indices]
test_labels = labels[test_indices]

os.makedirs("data/evaluation", exist_ok=True)

calibration_features.to_csv(
    "data/evaluation/reference_calibration_features.csv",
    index=False
)

test_features.to_csv(
    "data/evaluation/reference_test_features.csv",
    index=False
)

pd.DataFrame({
    "region": calibration_labels
}).to_csv(
    "data/evaluation/reference_calibration_labels.csv",
    index=False
)

pd.DataFrame({
    "region": test_labels
}).to_csv(
    "data/evaluation/reference_test_labels.csv",
    index=False
)


# Update reference_path in config.yaml recursively.
# Keep a backup of the original configuration.

config_path = "configs/config.yaml"
backup_path = "configs/config.before_independent_eval.yaml"

if not os.path.exists(backup_path):
    with open(config_path, "r", encoding="utf-8") as f:
        original_text = f.read()

    with open(backup_path, "w", encoding="utf-8") as f:
        f.write(original_text)


def update_reference_path(obj):

    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "reference_path":
                obj[key] = (
                    "data/evaluation/reference_calibration_features.csv"
                )
            else:
                update_reference_path(value)

    elif isinstance(obj, list):
        for item in obj:
            update_reference_path(item)


with open(config_path, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

update_reference_path(config)

with open(config_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(
        config,
        f,
        sort_keys=False
    )

print("\n========== INDEPENDENT SPLIT CREATED ==========")
print("Calibration records:", len(calibration_features))
print("Test records:", len(test_features))

print("\nCalibration distribution:")
print(pd.Series(calibration_labels).value_counts().sort_index())

print("\nTest distribution:")
print(pd.Series(test_labels).value_counts().sort_index())

print("\nConfig reference path updated to calibration features.")
print("Original config backup:", backup_path)
