
import os
import numpy as np
import pandas as pd
import torch

from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors


# ==================================================
# 1. LOAD DATA AND SAVED PREPROCESSOR
# ==================================================

train_df = pd.read_csv(
    "data/raw/biased_mixed_train.csv"
)

generated_df = pd.read_csv(
    "data/generated/accepted_mixed_samples.csv"
)

checkpoint = torch.load(
    "models/mixed_cvae.pt",
    map_location="cpu",
    weights_only=False
)

preprocessor = checkpoint["preprocessor"]

numerical_features = checkpoint["numerical_features"]
categorical_features = checkpoint["categorical_features"]

features = numerical_features + categorical_features

train_df = train_df[features].copy()
generated_df = generated_df[features].copy()

print("\n========== DATASET SIZES ==========")
print("Original:", len(train_df))
print("Generated:", len(generated_df))


# ==================================================
# 2. TRANSFORM DATA USING SAVED PREPROCESSOR
# ==================================================

X_train = np.asarray(
    preprocessor.transform(train_df),
    dtype=np.float64
)

X_generated = np.asarray(
    preprocessor.transform(generated_df),
    dtype=np.float64
)

if not np.isfinite(X_train).all():
    raise ValueError("Original encoded data contains non-finite values.")

if not np.isfinite(X_generated).all():
    raise ValueError("Generated encoded data contains non-finite values.")

print("\nEncoded feature dimensions:", X_train.shape[1])


# ==================================================
# 3. DIVERSITY: PAIRWISE DISTANCES
# ==================================================

def diversity_statistics(X):

    distances = pdist(X, metric="euclidean")

    return {
        "mean_pairwise_distance": float(np.mean(distances)),
        "median_pairwise_distance": float(np.median(distances)),
        "minimum_pairwise_distance": float(np.min(distances)),
        "maximum_pairwise_distance": float(np.max(distances))
    }


original_diversity = diversity_statistics(X_train)
generated_diversity = diversity_statistics(X_generated)

diversity_df = pd.DataFrame([
    {
        "dataset": "Original",
        **original_diversity
    },
    {
        "dataset": "Generated",
        **generated_diversity
    }
])

print("\n========== DIVERSITY ==========")
print(diversity_df.round(5).to_string(index=False))


# ==================================================
# 4. NOVELTY: NEAREST ORIGINAL RECORD
# ==================================================

nearest_model = NearestNeighbors(
    n_neighbors=1,
    metric="euclidean",
    algorithm="auto"
)

nearest_model.fit(X_train)

generated_to_train_distances, nearest_indices = (
    nearest_model.kneighbors(X_generated)
)

generated_to_train_distances = (
    generated_to_train_distances.ravel()
)

novelty_df = pd.DataFrame({
    "nearest_original_distance": generated_to_train_distances
})

print("\n========== NOVELTY ==========")

print(
    novelty_df["nearest_original_distance"]
    .describe(percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
    .round(5)
)


# ==================================================
# 5. ESTABLISH A NEAR-DUPLICATE THRESHOLD
# ==================================================

# Find each original record's nearest OTHER original record.
# The second neighbor excludes the record itself.

original_nn = NearestNeighbors(
    n_neighbors=2,
    metric="euclidean"
)

original_nn.fit(X_train)

original_neighbor_distances, _ = (
    original_nn.kneighbors(X_train)
)

original_leave_one_out_distances = (
    original_neighbor_distances[:, 1]
)

# A generated record closer than this threshold to an
# original record is unusually close relative to the
# original dataset's own nearest-neighbor distances.

near_duplicate_threshold = float(
    np.percentile(
        original_leave_one_out_distances,
        1
    )
)

near_duplicate_count = int(
    np.sum(
        generated_to_train_distances
        <= near_duplicate_threshold
    )
)

near_duplicate_rate = (
    near_duplicate_count / len(generated_df)
) * 100

print("\n========== NEAR-DUPLICATE ANALYSIS ==========")

print(
    "Original nearest-neighbor 1st percentile:",
    round(near_duplicate_threshold, 6)
)

print("Near-duplicate generated records:", near_duplicate_count)

print(
    "Near-duplicate rate:",
    round(near_duplicate_rate, 4),
    "%"
)


# ==================================================
# 6. EXACT DUPLICATE ANALYSIS
# ==================================================

# Compare raw feature values, not encoded distances.

original_records = set(
    map(
        tuple,
        train_df.astype(object).to_numpy()
    )
)

generated_records = list(
    map(
        tuple,
        generated_df.astype(object).to_numpy()
    )
)

exact_duplicate_count = sum(
    record in original_records
    for record in generated_records
)

generated_internal_duplicates = (
    generated_df.duplicated().sum()
)

exact_duplicate_rate = (
    exact_duplicate_count / len(generated_df)
) * 100

internal_duplicate_rate = (
    generated_internal_duplicates / len(generated_df)
) * 100

print("\n========== EXACT DUPLICATE ANALYSIS ==========")

print(
    "Generated records exactly matching original:",
    exact_duplicate_count
)

print(
    "Exact duplicate rate against original:",
    round(exact_duplicate_rate, 4),
    "%"
)

print(
    "Repeated records within generated dataset:",
    generated_internal_duplicates
)

print(
    "Internal generated duplicate rate:",
    round(internal_duplicate_rate, 4),
    "%"
)


# ==================================================
# 7. SAVE RESULTS
# ==================================================

os.makedirs("data/evaluation", exist_ok=True)

diversity_df.to_csv(
    "data/evaluation/diversity_summary.csv",
    index=False
)

novelty_summary = pd.DataFrame([{
    "mean_nearest_original_distance": np.mean(
        generated_to_train_distances
    ),
    "median_nearest_original_distance": np.median(
        generated_to_train_distances
    ),
    "minimum_nearest_original_distance": np.min(
        generated_to_train_distances
    ),
    "maximum_nearest_original_distance": np.max(
        generated_to_train_distances
    ),
    "near_duplicate_threshold": near_duplicate_threshold,
    "near_duplicate_count": near_duplicate_count,
    "near_duplicate_rate_percent": near_duplicate_rate,
    "exact_duplicate_count": exact_duplicate_count,
    "exact_duplicate_rate_percent": exact_duplicate_rate,
    "internal_duplicate_count": generated_internal_duplicates,
    "internal_duplicate_rate_percent": internal_duplicate_rate
}])

novelty_summary.to_csv(
    "data/evaluation/novelty_summary.csv",
    index=False
)

novelty_df.to_csv(
    "data/evaluation/generated_nearest_distances.csv",
    index=False
)

print("\n========== EVALUATION COMPLETE ==========")

print("Saved:")
print("data/evaluation/diversity_summary.csv")
print("data/evaluation/novelty_summary.csv")
print("data/evaluation/generated_nearest_distances.csv")
