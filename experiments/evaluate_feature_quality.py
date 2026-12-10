
import os
import numpy as np
import pandas as pd
import torch

from scipy.stats import wasserstein_distance
from scipy.spatial.distance import jensenshannon


# ==================================================
# 1. LOAD DATA
# ==================================================

train_df = pd.read_csv(
    "data/raw/biased_mixed_train.csv"
)

generated_df = pd.read_csv(
    "data/generated/accepted_mixed_samples.csv"
)

reference_df = pd.read_csv(
    "data/evaluation/reference_mixed_features.csv"
)

checkpoint = torch.load(
    "models/mixed_cvae.pt",
    map_location="cpu",
    weights_only=False
)

numerical_features = checkpoint["numerical_features"]
categorical_features = checkpoint["categorical_features"]

augmented_df = pd.concat(
    [
        train_df,
        generated_df[numerical_features + categorical_features]
    ],
    ignore_index=True
)

print("\n========== DATASET SIZES ==========")
print("Original:", len(train_df))
print("Generated:", len(generated_df))
print("Augmented:", len(augmented_df))
print("Reference:", len(reference_df))


# ==================================================
# 2. NUMERICAL FEATURE DISTRIBUTION
# ==================================================

numeric_results = []

for feature in numerical_features:

    reference_values = pd.to_numeric(
        reference_df[feature],
        errors="coerce"
    ).dropna().to_numpy()

    original_values = pd.to_numeric(
        train_df[feature],
        errors="coerce"
    ).dropna().to_numpy()

    generated_values = pd.to_numeric(
        generated_df[feature],
        errors="coerce"
    ).dropna().to_numpy()

    augmented_values = pd.to_numeric(
        augmented_df[feature],
        errors="coerce"
    ).dropna().to_numpy()

    if min(
        len(reference_values),
        len(original_values),
        len(generated_values),
        len(augmented_values)
    ) == 0:
        raise ValueError(
            f"Feature {feature} has no valid values."
        )

    ref_std = np.std(reference_values)

    if ref_std == 0:
        ref_std = 1.0

    original_wd = wasserstein_distance(
        original_values,
        reference_values
    )

    generated_wd = wasserstein_distance(
        generated_values,
        reference_values
    )

    augmented_wd = wasserstein_distance(
        augmented_values,
        reference_values
    )

    numeric_results.append({
        "feature": feature,

        "original_wasserstein": original_wd,
        "generated_wasserstein": generated_wd,
        "augmented_wasserstein": augmented_wd,

        "original_normalized_wasserstein": (
            original_wd / ref_std
        ),

        "generated_normalized_wasserstein": (
            generated_wd / ref_std
        ),

        "augmented_normalized_wasserstein": (
            augmented_wd / ref_std
        )
    })

numeric_results_df = pd.DataFrame(numeric_results)

print("\n========== NUMERICAL FEATURE QUALITY ==========")
print(numeric_results_df.round(4).to_string(index=False))


# ==================================================
# 3. CATEGORICAL FEATURE DISTRIBUTION
# ==================================================

categorical_results = []

for feature in categorical_features:

    original = train_df[feature].dropna().astype(str)
    generated = generated_df[feature].dropna().astype(str)
    augmented = augmented_df[feature].dropna().astype(str)
    reference = reference_df[feature].dropna().astype(str)

    # Use a common category space for fair comparison.
    categories = sorted(
        set(original)
        | set(generated)
        | set(augmented)
        | set(reference)
    )

    def probability_distribution(series):
        counts = (
            series.value_counts()
            .reindex(categories, fill_value=0)
            .to_numpy(dtype=float)
        )

        return counts / counts.sum()

    reference_dist = probability_distribution(reference)

    original_dist = probability_distribution(original)
    generated_dist = probability_distribution(generated)
    augmented_dist = probability_distribution(augmented)

    original_js = jensenshannon(
        original_dist,
        reference_dist,
        base=2
    )

    generated_js = jensenshannon(
        generated_dist,
        reference_dist,
        base=2
    )

    augmented_js = jensenshannon(
        augmented_dist,
        reference_dist,
        base=2
    )

    categorical_results.append({
        "feature": feature,
        "original_js_distance": original_js,
        "generated_js_distance": generated_js,
        "augmented_js_distance": augmented_js
    })

categorical_results_df = pd.DataFrame(
    categorical_results
)

print("\n========== CATEGORICAL FEATURE QUALITY ==========")
print(categorical_results_df.round(4).to_string(index=False))


# ==================================================
# 4. NUMERICAL CORRELATION COMPARISON
# ==================================================

correlation_results = []

if len(numerical_features) >= 2:

    original_corr = train_df[
        numerical_features
    ].corr()

    generated_corr = generated_df[
        numerical_features
    ].corr()

    augmented_corr = augmented_df[
        numerical_features
    ].corr()

    reference_corr = reference_df[
        numerical_features
    ].corr()

    for i, feature_a in enumerate(numerical_features):

        for feature_b in numerical_features[i + 1:]:

            reference_value = reference_corr.loc[
                feature_a, feature_b
            ]

            original_value = original_corr.loc[
                feature_a, feature_b
            ]

            generated_value = generated_corr.loc[
                feature_a, feature_b
            ]

            augmented_value = augmented_corr.loc[
                feature_a, feature_b
            ]

            correlation_results.append({
                "feature_1": feature_a,
                "feature_2": feature_b,

                "reference_correlation": reference_value,
                "original_correlation": original_value,
                "generated_correlation": generated_value,
                "augmented_correlation": augmented_value,

                "original_absolute_error": abs(
                    original_value - reference_value
                ),

                "generated_absolute_error": abs(
                    generated_value - reference_value
                ),

                "augmented_absolute_error": abs(
                    augmented_value - reference_value
                )
            })

correlation_results_df = pd.DataFrame(
    correlation_results
)

print("\n========== NUMERICAL CORRELATION COMPARISON ==========")

if len(correlation_results_df):
    print(correlation_results_df.round(4).to_string(index=False))
else:
    print("Not enough numerical features for correlation analysis.")


# ==================================================
# 5. SAVE RESULTS
# ==================================================

os.makedirs("data/evaluation", exist_ok=True)

numeric_results_df.to_csv(
    "data/evaluation/numerical_quality.csv",
    index=False
)

categorical_results_df.to_csv(
    "data/evaluation/categorical_quality.csv",
    index=False
)

correlation_results_df.to_csv(
    "data/evaluation/correlation_quality.csv",
    index=False
)

print("\n========== EVALUATION COMPLETE ==========")

print("Saved:")
print("data/evaluation/numerical_quality.csv")
print("data/evaluation/categorical_quality.csv")
print("data/evaluation/correlation_quality.csv")
