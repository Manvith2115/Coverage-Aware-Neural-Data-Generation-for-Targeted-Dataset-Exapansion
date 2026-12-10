
import os
import numpy as np
import pandas as pd
import torch
import yaml


# ==================================================
# 1. LOAD CONFIGURATION AND DATA
# ==================================================

with open("configs/config.yaml", "r") as file:
    config = yaml.safe_load(file)

train_df = pd.read_csv(config["dataset"]["file_path"])

reference_df = pd.read_csv(
    "data/evaluation/reference_mixed_features.csv"
)

accepted_df = pd.read_csv(
    "data/generated/accepted_mixed_samples.csv"
)

checkpoint = torch.load(
    "models/mixed_cvae.pt",
    map_location="cpu",
    weights_only=False
)

preprocessor = checkpoint["preprocessor"]
kmeans = checkpoint["kmeans"]

n_clusters = int(checkpoint["n_clusters"])

feature_columns = (
    checkpoint["numerical_features"]
    + checkpoint["categorical_features"]
)

# Ensure all datasets use identical feature columns.
for name, df in [
    ("Training", train_df),
    ("Reference", reference_df),
    ("Accepted", accepted_df)
]:
    missing = set(feature_columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} dataset is missing features: {missing}"
        )

print("\n========== DATASET SIZES ==========")
print("Original training:", len(train_df))
print("Accepted generated:", len(accepted_df))
print("Reference:", len(reference_df))

augmented_df = pd.concat(
    [train_df, accepted_df[feature_columns]],
    ignore_index=True
)

print("Augmented:", len(augmented_df))


# ==================================================
# 2. ASSIGN CLUSTERS USING SAVED KMEANS
# ==================================================

def predict_clusters(df):
    X = preprocessor.transform(df[feature_columns])
    return kmeans.predict(X)


train_labels = predict_clusters(train_df)
augmented_labels = predict_clusters(augmented_df)
reference_labels = predict_clusters(reference_df)


# ==================================================
# 3. CALCULATE CLUSTER DISTRIBUTIONS
# ==================================================

def get_distribution(labels, n_clusters):
    counts = np.bincount(
        labels,
        minlength=n_clusters
    )

    percentages = counts / len(labels) * 100

    return counts, percentages


train_counts, train_pct = get_distribution(
    train_labels, n_clusters
)

aug_counts, aug_pct = get_distribution(
    augmented_labels, n_clusters
)

ref_counts, ref_pct = get_distribution(
    reference_labels, n_clusters
)


# ==================================================
# 4. CALCULATE COVERAGE GAPS
# ==================================================

# Total variation distance:
# Half the sum of absolute differences between
# the two cluster-proportion distributions.

original_gap = 0.5 * np.abs(
    train_pct - ref_pct
).sum()

augmented_gap = 0.5 * np.abs(
    aug_pct - ref_pct
).sum()

gap_reduction = (
    (original_gap - augmented_gap) / original_gap * 100
    if original_gap > 0 else 0
)


# ==================================================
# 5. DISPLAY RESULTS
# ==================================================

results = pd.DataFrame({
    "cluster": range(n_clusters),

    "original_count": train_counts,
    "original_percentage": train_pct,

    "augmented_count": aug_counts,
    "augmented_percentage": aug_pct,

    "reference_count": ref_counts,
    "reference_percentage": ref_pct,

    "original_absolute_gap": np.abs(
        train_pct - ref_pct
    ),

    "augmented_absolute_gap": np.abs(
        aug_pct - ref_pct
    )
})

print("\n========== CLUSTER DISTRIBUTION ==========")
print(results.round(2).to_string(index=False))

print("\n========== COVERAGE IMPROVEMENT ==========")

print(f"Original coverage gap: {original_gap:.2f}%")
print(f"Augmented coverage gap: {augmented_gap:.2f}%")
print(f"Coverage gap reduction: {gap_reduction:.2f}%")


# ==================================================
# 6. SAVE RESULTS
# ==================================================

os.makedirs("data/evaluation", exist_ok=True)

results.to_csv(
    "data/evaluation/coverage_comparison.csv",
    index=False
)

summary = pd.DataFrame([{
    "original_records": len(train_df),
    "accepted_generated_records": len(accepted_df),
    "augmented_records": len(augmented_df),
    "reference_records": len(reference_df),
    "original_coverage_gap": original_gap,
    "augmented_coverage_gap": augmented_gap,
    "coverage_gap_reduction_percentage": gap_reduction
}])

summary.to_csv(
    "data/evaluation/coverage_improvement_summary.csv",
    index=False
)

print("\nSaved:")
print("data/evaluation/coverage_comparison.csv")
print("data/evaluation/coverage_improvement_summary.csv")
