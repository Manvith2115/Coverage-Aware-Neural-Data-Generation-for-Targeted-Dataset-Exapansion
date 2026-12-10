
import os
import numpy as np
import pandas as pd
import torch

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix,
    classification_report
)


# =========================================================
# 1. LOAD DATA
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
# 2. EXTRACT GROUND-TRUTH LABEL COLUMNS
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
        f"Cannot identify the label column in {filename}. "
        f"Columns found: {list(df.columns)}. "
        "Set the correct column manually in extract_labels()."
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
    raise ValueError("Training features and labels have different lengths.")

if len(reference_df) != len(y_reference):
    raise ValueError("Reference features and labels have different lengths.")

train_df = train_df[features]
generated_df = generated_df[features]
reference_df = reference_df[features]


# =========================================================
# 3. MAP KMEANS CLUSTERS TO TRUE REGIONS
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

train_clusters = kmeans.predict(X_train)
generated_clusters = kmeans.predict(X_generated)

cluster_to_region = {}

for cluster in np.unique(train_clusters):

    mask = train_clusters == cluster

    values, counts = np.unique(
        y_train[mask],
        return_counts=True
    )

    cluster_to_region[cluster] = values[np.argmax(counts)]

    print(
        f"Cluster {cluster} -> Region "
        f"{cluster_to_region[cluster]} "
        f"({counts.max() / counts.sum() * 100:.2f}% mapping purity)"
    )

y_generated = np.array([
    cluster_to_region[cluster]
    for cluster in generated_clusters
])

print("\nGenerated proxy-label distribution:")
print(pd.Series(y_generated).value_counts().sort_index())


# =========================================================
# 4. SPLIT REFERENCE INTO VALIDATION AND TEST SETS
# =========================================================

indices = np.arange(len(reference_df))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.25,
    random_state=42,
    stratify=y_reference
)

X_test = X_reference[test_indices]
y_test = y_reference[test_indices]

print("\nReference test records:", len(y_test))


# =========================================================
# 5. PREPARE THREE TRAINING DATASETS
# =========================================================

# Experiment A: Original data
X_original = X_train
y_original = y_train


# Experiment B: Original + generated data
X_augmented = np.vstack([
    X_train,
    X_generated
])

y_augmented = np.concatenate([
    y_train,
    y_generated
])


# Experiment C: Random oversampling of original data
rng = np.random.default_rng(42)

classes, counts = np.unique(
    y_train,
    return_counts=True
)

target_count = counts.max()

oversampled_indices = []

for cls in classes:

    class_indices = np.where(y_train == cls)[0]

    selected = rng.choice(
        class_indices,
        size=target_count,
        replace=True
    )

    oversampled_indices.extend(selected)

oversampled_indices = np.array(oversampled_indices)
rng.shuffle(oversampled_indices)

X_oversampled = X_train[oversampled_indices]
y_oversampled = y_train[oversampled_indices]


# =========================================================
# 6. TRAIN AND EVALUATE MODELS
# =========================================================

def train_and_evaluate(name, X, y):

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X, y)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_test,
        predictions
    )

    minority_class = classes[np.argmin(counts)]

    minority_recall = recall_score(
        y_test,
        predictions,
        labels=[minority_class],
        average="macro",
        zero_division=0
    )

    print(f"\n========== {name} ==========")
    print("Training records:", len(X))
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print(f"Minority Region Recall: {minority_recall:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    return {
        "experiment": name,
        "training_records": len(X),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc,
        "minority_recall": minority_recall
    }, predictions


results = []

original_result, original_predictions = train_and_evaluate(
    "Original",
    X_original,
    y_original
)

augmented_result, augmented_predictions = train_and_evaluate(
    "Augmented",
    X_augmented,
    y_augmented
)

oversampled_result, oversampled_predictions = train_and_evaluate(
    "Random Oversampling",
    X_oversampled,
    y_oversampled
)

results.extend([
    original_result,
    augmented_result,
    oversampled_result
])


# =========================================================
# 7. SAVE RESULTS
# =========================================================

os.makedirs("data/evaluation", exist_ok=True)

results_df = pd.DataFrame(results)

results_df.to_csv(
    "data/evaluation/downstream_performance.csv",
    index=False
)

prediction_df = pd.DataFrame({
    "true_region": y_test,
    "original_prediction": original_predictions,
    "augmented_prediction": augmented_predictions,
    "oversampling_prediction": oversampled_predictions
})

prediction_df.to_csv(
    "data/evaluation/downstream_predictions.csv",
    index=False
)

for name, predictions in [
    ("original", original_predictions),
    ("augmented", augmented_predictions),
    ("oversampling", oversampled_predictions)
]:

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=classes
    )

    pd.DataFrame(
        matrix,
        index=classes,
        columns=classes
    ).to_csv(
        f"data/evaluation/confusion_matrix_{name}.csv"
    )


# =========================================================
# 8. FINAL SUMMARY
# =========================================================

print("\n========== FINAL COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

print("\nSaved results in data/evaluation/")
