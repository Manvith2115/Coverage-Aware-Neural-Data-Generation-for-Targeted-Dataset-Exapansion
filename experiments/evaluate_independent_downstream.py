
import os
import numpy as np
import pandas as pd
import torch

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    recall_score
)

# ---------------- CONFIGURATION ----------------

SEEDS = [11, 22, 33, 42, 55]
CONFIDENCE_THRESHOLD = 0.80

# ---------------- LOAD DATA ----------------

train = pd.read_csv("data/raw/biased_mixed_train.csv")
generated = pd.read_csv("data/generated/accepted_mixed_samples.csv")

train_labels_df = pd.read_csv(
    "data/evaluation/train_ground_truth_labels.csv"
)

test = pd.read_csv(
    "data/evaluation/reference_test_features.csv"
)

test_labels_df = pd.read_csv(
    "data/evaluation/reference_test_labels.csv"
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


def get_labels(df):
    df = df.loc[
        :,
        ~df.columns.astype(str).str.startswith("Unnamed")
    ]

    if len(df.columns) == 1:
        return df.iloc[:, 0].to_numpy()

    candidates = [
        c for c in df.columns
        if any(
            word in str(c).lower()
            for word in ["label", "region", "target", "class"]
        )
    ]

    if len(candidates) != 1:
        raise ValueError(f"Cannot identify label column: {list(df.columns)}")

    return df[candidates[0]].to_numpy()


y_train = get_labels(train_labels_df)
y_test = get_labels(test_labels_df)

train = train[features]
generated = generated[features]
test = test[features]

if len(test) != 750 or len(y_test) != 750:
    raise ValueError("Expected the saved 750-record test set.")

X_train = np.asarray(preprocessor.transform(train))
X_generated = np.asarray(preprocessor.transform(generated))
X_test = np.asarray(preprocessor.transform(test))

# ---------------- GENERATED PROXY LABELS ----------------

train_clusters = kmeans.predict(X_train)
generated_clusters = kmeans.predict(X_generated)

cluster_to_region = {}

for cluster in np.unique(train_clusters):
    mask = train_clusters == cluster
    values, counts = np.unique(y_train[mask], return_counts=True)

    cluster_to_region[cluster] = values[np.argmax(counts)]

y_generated_cluster = np.array([
    cluster_to_region[c] for c in generated_clusters
])

print("Cluster-to-region mapping:", cluster_to_region)

# Confidence model: trained only on original labelled data.
labeler = RandomForestClassifier(
    n_estimators=300,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

labeler.fit(X_train, y_train)

probabilities = labeler.predict_proba(X_generated)

y_generated_confident = labeler.classes_[
    np.argmax(probabilities, axis=1)
]

confidence = np.max(probabilities, axis=1)
mask = confidence >= CONFIDENCE_THRESHOLD

X_confident = X_generated[mask]
y_confident = y_generated_confident[mask]

print("\nGenerated records:", len(X_generated))
print("Confidence-filtered records:", len(X_confident))
print("Confidence acceptance rate:", round(mask.mean() * 100, 2), "%")

# ---------------- EXPERIMENTS ----------------

X_all = np.vstack([X_train, X_generated])
y_all = np.concatenate([y_train, y_generated_cluster])

X_filtered = np.vstack([X_train, X_confident])
y_filtered = np.concatenate([y_train, y_confident])

minority_class = min(
    np.unique(y_train),
    key=lambda cls: np.sum(y_train == cls)
)


def random_oversample(X, y, seed):
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    target_count = max(np.sum(y == c) for c in classes)

    indices = []

    for cls in classes:
        class_indices = np.where(y == cls)[0]

        selected = rng.choice(
            class_indices,
            size=target_count,
            replace=len(class_indices) < target_count
        )

        indices.extend(selected)

    indices = np.asarray(indices)
    rng.shuffle(indices)

    return X[indices], y[indices]


def evaluate(name, X, y, seed):
    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1
    )

    model.fit(X, y)
    predictions = model.predict(X_test)

    return {
        "seed": seed,
        "experiment": name,
        "training_records": len(X),
        "accuracy": accuracy_score(y_test, predictions),
        "macro_f1": f1_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "minority_recall": recall_score(
            y_test,
            predictions,
            labels=[minority_class],
            average="macro",
            zero_division=0
        )
    }


# ---------------- MULTI-SEED RUN ----------------

results = []

for seed in SEEDS:
    print(f"\nRunning seed {seed}...")

    results.append(
        evaluate("Original", X_train, y_train, seed)
    )

    results.append(
        evaluate("All Generated", X_all, y_all, seed)
    )

    results.append(
        evaluate("Confidence Filtered", X_filtered, y_filtered, seed)
    )

    X_balanced, y_balanced = random_oversample(
        X_filtered, y_filtered, seed
    )

    results.append(
        evaluate(
            "Filtered + Balanced",
            X_balanced,
            y_balanced,
            seed
        )
    )

results_df = pd.DataFrame(results)

# Per-seed results
os.makedirs("data/evaluation", exist_ok=True)

results_df.to_csv(
    "data/evaluation/independent_downstream_per_seed.csv",
    index=False
)

# Mean and standard deviation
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

summary.to_csv(
    "data/evaluation/independent_downstream_summary.csv",
    index=False
)

print("\n========== FIVE-SEED RESULTS ==========")
print(results_df.round(4).to_string(index=False))

print("\n========== MEAN AND STANDARD DEVIATION ==========")
print(summary.round(4).to_string(index=False))

print("\nResults saved in data/evaluation/")
