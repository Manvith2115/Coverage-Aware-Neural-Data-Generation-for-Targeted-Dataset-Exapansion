
import os
import numpy as np
import pandas as pd
import torch

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    recall_score,
    classification_report
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

CONFIDENCE_THRESHOLD = 0.80
RANDOM_STATE = 42


# =========================================================
# 2. LOAD DATA
# =========================================================

train_df = pd.read_csv("data/raw/biased_mixed_train.csv")
generated_df = pd.read_csv("data/generated/accepted_mixed_samples.csv")
reference_df = pd.read_csv("data/evaluation/reference_mixed_features.csv")

train_labels_df = pd.read_csv(
    "data/evaluation/train_ground_truth_labels.csv"
)

reference_labels_df = pd.read_csv(
    "data/evaluation/reference_ground_truth_labels.csv"
)

checkpoint = torch.load(
    "models/mixed_cvae.pt",
    map_location="cpu",
    weights_only=False
)

preprocessor = checkpoint["preprocessor"]
kmeans = checkpoint["kmeans"]

features = (
    checkpoint["numerical_features"]
    + checkpoint["categorical_features"]
)


# =========================================================
# 3. EXTRACT LABELS
# =========================================================

def extract_labels(df, filename):

    df = df.loc[
        :,
        ~df.columns.astype(str).str.startswith("Unnamed")
    ]

    if len(df.columns) == 1:
        return df.iloc[:, 0].to_numpy()

    candidates = [
        col for col in df.columns
        if any(
            word in str(col).lower()
            for word in ["label", "region", "target", "class"]
        )
    ]

    if len(candidates) == 1:
        return df[candidates[0]].to_numpy()

    raise ValueError(
        f"Cannot identify label column in {filename}. "
        f"Columns: {list(df.columns)}"
    )


y_train = extract_labels(
    train_labels_df,
    "train_ground_truth_labels.csv"
)

y_reference = extract_labels(
    reference_labels_df,
    "reference_ground_truth_labels.csv"
)

if len(train_df) != len(y_train):
    raise ValueError("Training feature/label length mismatch.")

if len(reference_df) != len(y_reference):
    raise ValueError("Reference feature/label length mismatch.")

train_df = train_df[features]
generated_df = generated_df[features]
reference_df = reference_df[features]


# =========================================================
# 4. TRANSFORM FEATURES
# =========================================================

X_train = np.asarray(
    preprocessor.transform(train_df),
    dtype=np.float64
)

X_generated = np.asarray(
    preprocessor.transform(generated_df),
    dtype=np.float64
)

X_reference = np.asarray(
    preprocessor.transform(reference_df),
    dtype=np.float64
)


# =========================================================
# 5. EXISTING KMEANS-BASED PROXY LABELS
# =========================================================

train_clusters = kmeans.predict(X_train)
generated_clusters = kmeans.predict(X_generated)

cluster_to_region = {}

print("\n========== CLUSTER MAPPING ==========")

for cluster in np.unique(train_clusters):

    mask = train_clusters == cluster

    values, counts = np.unique(
        y_train[mask],
        return_counts=True
    )

    majority_index = np.argmax(counts)

    cluster_to_region[cluster] = values[majority_index]

    purity = counts[majority_index] / counts.sum()

    print(
        f"Cluster {cluster} -> Region "
        f"{cluster_to_region[cluster]} "
        f"({purity:.2%} purity)"
    )

y_generated_cluster = np.array([
    cluster_to_region[c]
    for c in generated_clusters
])


# =========================================================
# 6. TRAIN A LABELING CLASSIFIER
# =========================================================

# This model is trained only on original records.
# It predicts proxy labels for generated records.

labeling_model = RandomForestClassifier(
    n_estimators=300,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

labeling_model.fit(X_train, y_train)

generated_probabilities = (
    labeling_model.predict_proba(X_generated)
)

generated_predictions = (
    labeling_model.classes_[
        np.argmax(generated_probabilities, axis=1)
    ]
)

generated_confidence = np.max(
    generated_probabilities,
    axis=1
)

confidence_mask = (
    generated_confidence >= CONFIDENCE_THRESHOLD
)

X_confident = X_generated[confidence_mask]
y_confident = generated_predictions[confidence_mask]

print("\n========== CONFIDENCE FILTERING ==========")

print("Total generated:", len(X_generated))
print("Accepted by confidence:", len(X_confident))
print("Rejected by confidence:", np.sum(~confidence_mask))

print(
    "Confidence acceptance rate:",
    f"{confidence_mask.mean() * 100:.2f}%"
)

print("\nPredicted generated-label distribution:")
print(
    pd.Series(y_confident)
    .value_counts()
    .sort_index()
)


# =========================================================
# 7. CREATE COMMON REFERENCE TEST SET
# =========================================================

indices = np.arange(len(reference_df))

_, test_indices = train_test_split(
    indices,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y_reference
)

X_test = X_reference[test_indices]
y_test = y_reference[test_indices]


# =========================================================
# 8. CREATE EXPERIMENT DATASETS
# =========================================================

# A: Original
X_original = X_train
y_original = y_train


# B: All generated with KMeans-derived labels
X_all = np.vstack([
    X_train,
    X_generated
])

y_all = np.concatenate([
    y_train,
    y_generated_cluster
])


# C: Confidence-filtered generated records
X_filtered = np.vstack([
    X_train,
    X_confident
])

y_filtered = np.concatenate([
    y_train,
    y_confident
])


# D: Confidence-filtered + random oversampling
rng = np.random.default_rng(RANDOM_STATE)

classes = np.unique(y_train)
max_count = max(
    np.sum(y_filtered == cls)
    for cls in classes
)

balanced_indices = []

for cls in classes:

    class_indices = np.where(
        y_filtered == cls
    )[0]

    selected = rng.choice(
        class_indices,
        size=max_count,
        replace=len(class_indices) < max_count
    )

    balanced_indices.extend(selected)

balanced_indices = np.array(balanced_indices)
rng.shuffle(balanced_indices)

X_balanced = X_filtered[balanced_indices]
y_balanced = y_filtered[balanced_indices]


# =========================================================
# 9. TRAIN AND EVALUATE
# =========================================================

minority_class = min(
    np.unique(y_train),
    key=lambda cls: np.sum(y_train == cls)
)


def evaluate(name, X, y):

    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X, y)

    predictions = model.predict(X_test)

    metrics = {
        "experiment": name,
        "training_records": len(X),
        "accuracy": accuracy_score(y_test, predictions),
        "macro_f1": f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_test,
            predictions
        ),
        "minority_recall": recall_score(
            y_test,
            predictions,
            labels=[minority_class],
            average="macro",
            zero_division=0
        )
    }

    print(f"\n========== {name} ==========")
    print("Training records:", len(X))

    for metric, value in metrics.items():
        if metric not in ["experiment", "training_records"]:
            print(f"{metric}: {value:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    return metrics


results = []

results.append(
    evaluate("A - Original", X_original, y_original)
)

results.append(
    evaluate("B - All Generated", X_all, y_all)
)

results.append(
    evaluate("C - Confidence Filtered", X_filtered, y_filtered)
)

results.append(
    evaluate(
        "D - Filtered + Balanced",
        X_balanced,
        y_balanced
    )
)


# =========================================================
# 10. SAVE RESULTS
# =========================================================

os.makedirs("data/evaluation", exist_ok=True)

results_df = pd.DataFrame(results)

results_df.to_csv(
    "data/evaluation/confidence_augmentation_results.csv",
    index=False
)

print("\n========== FINAL COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

print(
    "\nSaved: data/evaluation/"
    "confidence_augmentation_results.csv"
)
