
import os
import numpy as np
import pandas as pd
import torch

from scipy.stats import wasserstein_distance
from scipy.spatial.distance import jensenshannon

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    recall_score
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

SEEDS = [11, 22, 33, 42, 55]
CONFIDENCE_THRESHOLD = 0.80

OUTPUT_DIR = "data/evaluation"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================================================
# 2. LOAD DATA
# =========================================================

train = pd.read_csv("data/raw/biased_mixed_train.csv")

generated = pd.read_csv(
    "data/generated/accepted_mixed_samples.csv"
)

fresh = pd.read_csv(
    "data/evaluation/fresh_reference_features.csv"
)

fresh_labels_df = pd.read_csv(
    "data/evaluation/fresh_reference_labels.csv"
)

checkpoint = torch.load(
    "models/mixed_cvae.pt",
    map_location="cpu",
    weights_only=False
)

preprocessor = checkpoint["preprocessor"]
kmeans = checkpoint["kmeans"]

numerical_features = checkpoint["numerical_features"]
categorical_features = checkpoint["categorical_features"]

features = numerical_features + categorical_features


# =========================================================
# 3. VALIDATE DATA
# =========================================================

def extract_labels(df):

    if "region_id" not in df.columns:
        raise ValueError(
            "Expected region_id column in fresh reference labels."
        )

    return df["region_id"].to_numpy()


y_fresh = extract_labels(fresh_labels_df)

train = train[features].copy()
generated = generated[features].copy()
fresh = fresh[features].copy()

if len(fresh) != 3000 or len(y_fresh) != 3000:
    raise ValueError("Fresh reference must contain 3000 records.")

if len(generated) == 0:
    raise ValueError("No accepted generated records found.")

if not np.isfinite(
    np.asarray(preprocessor.transform(fresh), dtype=float)
).all():
    raise ValueError("Fresh reference contains invalid encoded values.")

print("\n========== DATASET SIZES ==========")
print("Original:", len(train))
print("Generated:", len(generated))
print("Augmented:", len(train) + len(generated))
print("Fresh independent reference:", len(fresh))

print("\nFresh ground-truth distribution:")
print(pd.Series(y_fresh).value_counts().sort_index())


# =========================================================
# 4. TRANSFORM USING SAVED PREPROCESSOR
# =========================================================

X_train = np.asarray(
    preprocessor.transform(train),
    dtype=np.float64
)

X_generated = np.asarray(
    preprocessor.transform(generated),
    dtype=np.float64
)

X_fresh = np.asarray(
    preprocessor.transform(fresh),
    dtype=np.float64
)

X_augmented = np.vstack([
    X_train,
    X_generated
])


# =========================================================
# 5. CLUSTER COVERAGE EVALUATION
# =========================================================

train_clusters = kmeans.predict(X_train)
generated_clusters = kmeans.predict(X_generated)
fresh_clusters = kmeans.predict(X_fresh)

augmented_clusters = np.concatenate([
    train_clusters,
    generated_clusters
])

n_clusters = checkpoint["n_clusters"]

def cluster_proportions(labels):
    counts = np.bincount(
        labels,
        minlength=n_clusters
    )
    return counts / counts.sum()


p_train = cluster_proportions(train_clusters)
p_generated = cluster_proportions(generated_clusters)
p_augmented = cluster_proportions(augmented_clusters)
p_fresh = cluster_proportions(fresh_clusters)


def total_variation_distance(p, q):
    return 0.5 * np.abs(p - q).sum()


coverage_rows = []

for cluster in range(n_clusters):
    coverage_rows.append({
        "cluster": cluster,
        "original_percentage": p_train[cluster] * 100,
        "generated_percentage": p_generated[cluster] * 100,
        "augmented_percentage": p_augmented[cluster] * 100,
        "fresh_reference_percentage": p_fresh[cluster] * 100
    })

coverage_df = pd.DataFrame(coverage_rows)

original_tv = total_variation_distance(p_train, p_fresh)
generated_tv = total_variation_distance(p_generated, p_fresh)
augmented_tv = total_variation_distance(p_augmented, p_fresh)

print("\n========== CLUSTER COVERAGE ==========")
print(coverage_df.round(3).to_string(index=False))

print("\nOriginal vs fresh TV distance:", round(original_tv, 5))
print("Generated vs fresh TV distance:", round(generated_tv, 5))
print("Augmented vs fresh TV distance:", round(augmented_tv, 5))

if original_tv > 0:
    reduction = (
        (original_tv - augmented_tv) / original_tv
    ) * 100
    print("Coverage gap reduction:", round(reduction, 2), "%")

coverage_df.to_csv(
    f"{OUTPUT_DIR}/final_independent_coverage.csv",
    index=False
)


# =========================================================
# 6. FEATURE DISTRIBUTION EVALUATION
# =========================================================

numerical_rows = []

for feature in numerical_features:

    original_distance = wasserstein_distance(
        train[feature],
        fresh[feature]
    )

    generated_distance = wasserstein_distance(
        generated[feature],
        fresh[feature]
    )

    augmented_distance = wasserstein_distance(
        pd.concat([train[feature], generated[feature]]),
        fresh[feature]
    )

    numerical_rows.append({
        "feature": feature,
        "original_wasserstein": original_distance,
        "generated_wasserstein": generated_distance,
        "augmented_wasserstein": augmented_distance
    })


def js_distance(series_a, series_b, categories):

    a = (
        series_a.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
        .to_numpy()
    )

    b = (
        series_b.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
        .to_numpy()
    )

    return float(jensenshannon(a, b, base=2))


categorical_rows = []

for feature in categorical_features:

    categories = sorted(
        set(train[feature].dropna().unique())
        | set(generated[feature].dropna().unique())
        | set(fresh[feature].dropna().unique())
    )

    categorical_rows.append({
        "feature": feature,
        "original_js_distance": js_distance(
            train[feature], fresh[feature], categories
        ),
        "generated_js_distance": js_distance(
            generated[feature], fresh[feature], categories
        ),
        "augmented_js_distance": js_distance(
            pd.concat([
                train[feature],
                generated[feature]
            ]),
            fresh[feature],
            categories
        )
    })


numerical_df = pd.DataFrame(numerical_rows)
categorical_df = pd.DataFrame(categorical_rows)

print("\n========== NUMERICAL FEATURE QUALITY ==========")
print(numerical_df.round(5).to_string(index=False))

print("\n========== CATEGORICAL FEATURE QUALITY ==========")
print(categorical_df.round(5).to_string(index=False))

numerical_df.to_csv(
    f"{OUTPUT_DIR}/final_independent_numerical_quality.csv",
    index=False
)

categorical_df.to_csv(
    f"{OUTPUT_DIR}/final_independent_categorical_quality.csv",
    index=False
)



# =========================================================
# 7. GENERATE PROXY LABELS USING ORIGINAL TRAINING DATA
# =========================================================

# Load the complete training labels ONCE.
y_train = pd.read_csv(
    "data/evaluation/train_ground_truth_labels.csv"
)["region_id"].to_numpy()

if len(y_train) != len(X_train):
    raise ValueError(
        f"Training feature-label mismatch: "
        f"{len(X_train)} features, {len(y_train)} labels"
    )

train_cluster_to_region = {}

for cluster in np.unique(train_clusters):

    mask = train_clusters == cluster

    cluster_true_labels = y_train[mask]

    values, counts = np.unique(
        cluster_true_labels,
        return_counts=True
    )

    majority_index = np.argmax(counts)

    majority_region = values[majority_index]
    purity = counts[majority_index] / counts.sum()

    train_cluster_to_region[cluster] = majority_region

    print(
        f"Cluster {cluster} -> Region {majority_region} "
        f"({purity:.2%} purity)"
    )


# Assign proxy labels to generated records.
y_generated_cluster = np.array([
    train_cluster_to_region[c]
    for c in generated_clusters
])


# =========================================================
# 8. CONFIDENCE FILTERING
# =========================================================

# Train the labeler exclusively on original training data.

labeler = RandomForestClassifier(
    n_estimators=300,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

labeler.fit(X_train, y_train)

generated_probabilities = labeler.predict_proba(X_generated)

y_generated_confident = labeler.classes_[
    np.argmax(generated_probabilities, axis=1)
]

confidence = np.max(generated_probabilities, axis=1)

confidence_mask = confidence >= CONFIDENCE_THRESHOLD

X_confident = X_generated[confidence_mask]
y_confident = y_generated_confident[confidence_mask]

print("\n========== CONFIDENCE FILTERING ==========")
print("Generated:", len(X_generated))
print("Accepted:", len(X_confident))
print("Rejected:", np.sum(~confidence_mask))
print(
    "Acceptance rate:",
    round(confidence_mask.mean() * 100, 2),
    "%"
)



# =========================================================
# 9. PREPARE DOWNSTREAM DATASETS
# =========================================================

X_all = np.vstack([
    X_train,
    X_generated
])

y_all = np.concatenate([
    y_train,
    y_generated_cluster
])

X_filtered = np.vstack([
    X_train,
    X_confident
])

y_filtered = np.concatenate([
    y_train,
    y_confident
])


# =========================================================
# 10. MULTI-SEED DOWNSTREAM EVALUATION
# =========================================================


class_counts = pd.Series(y_train).value_counts().sort_index()
minority_class = class_counts.idxmin()

print("\n========== CLASS DISTRIBUTION ==========")
print(class_counts)
print("Actual minority class:", minority_class)


def evaluate_model(name, X, y, seed):

    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1
    )

    model.fit(X, y)

    predictions = model.predict(X_fresh)

    return {
        "seed": seed,
        "experiment": name,
        "training_records": len(X),
        "accuracy": accuracy_score(
            y_fresh, predictions
        ),
        "macro_f1": f1_score(
            y_fresh,
            predictions,
            average="macro",
            zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_fresh, predictions
        ),
        "minority_recall": recall_score(
            y_fresh,
            predictions,
            labels=[minority_class],
            average="macro",
            zero_division=0
        )
    }


results = []

for seed in SEEDS:

    print(f"\nRunning downstream seed {seed}...")

    results.append(
        evaluate_model(
            "Original",
            X_train,
            y_train,
            seed
        )
    )

    results.append(
        evaluate_model(
            "All Generated",
            X_all,
            y_all,
            seed
        )
    )

    results.append(
        evaluate_model(
            "Confidence Filtered",
            X_filtered,
            y_filtered,
            seed
        )
    )


results_df = pd.DataFrame(results)

summary = (
    results_df
    .groupby("experiment")
    .agg({
        "accuracy": ["mean", "std"],
        "macro_f1": ["mean", "std"],
        "balanced_accuracy": ["mean", "std"],
        "minority_recall": ["mean", "std"]
    })
)

summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary.columns
]

summary = summary.reset_index()

results_df.to_csv(
    f"{OUTPUT_DIR}/final_independent_downstream_per_seed.csv",
    index=False
)

summary.to_csv(
    f"{OUTPUT_DIR}/final_independent_downstream_summary.csv",
    index=False
)


# =========================================================
# 11. FINAL REPORT
# =========================================================

print("\n========== FINAL INDEPENDENT DOWNSTREAM RESULTS ==========")
print(results_df.round(4).to_string(index=False))

print("\n========== MEAN AND STANDARD DEVIATION ==========")
print(summary.round(4).to_string(index=False))

print("\n========== FINAL EVALUATION COMPLETE ==========")

print("Saved files:")
print("final_independent_coverage.csv")
print("final_independent_numerical_quality.csv")
print("final_independent_categorical_quality.csv")
print("final_independent_downstream_per_seed.csv")
print("final_independent_downstream_summary.csv")
