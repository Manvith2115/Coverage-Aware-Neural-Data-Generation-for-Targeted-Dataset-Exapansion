
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score


# 1. Load datasets and saved preprocessing pipeline

train = pd.read_csv("data/raw/biased_mixed_train.csv")
generated = pd.read_csv("data/generated/accepted_mixed_samples.csv")
reference = pd.read_csv("data/evaluation/reference_mixed_features.csv")

checkpoint = torch.load(
    "models/mixed_cvae.pt",
    map_location="cpu",
    weights_only=False
)

preprocessor = checkpoint["preprocessor"]
features = (
    checkpoint["numerical_features"]
    + checkpoint["categorical_features"]
)

train = train[features]
generated = generated[features]
reference = reference[features]

augmented = pd.concat(
    [train, generated],
    ignore_index=True
)


# 2. Transform using the saved training preprocessor

def transform(df):
    return np.asarray(
        preprocessor.transform(df),
        dtype=np.float64
    )


X_train = transform(train)
X_augmented = transform(augmented)
X_reference = transform(reference)


# 3. Compare two datasets using a classifier

def compare_datasets(X_a, X_b, name):

    # Balance both classes to avoid class-size effects.
    rng = np.random.default_rng(42)
    sample_size = min(len(X_a), len(X_b))

    indices_a = rng.choice(
        len(X_a), sample_size, replace=False
    )

    indices_b = rng.choice(
        len(X_b), sample_size, replace=False
    )

    X = np.vstack([
        X_a[indices_a],
        X_b[indices_b]
    ])

    y = np.concatenate([
        np.zeros(sample_size, dtype=int),
        np.ones(sample_size, dtype=int)
    ])

    X_train_split, X_test_split, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y
        )
    )

    classifier = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    classifier.fit(X_train_split, y_train)

    probabilities = classifier.predict_proba(
        X_test_split
    )[:, 1]

    predictions = classifier.predict(X_test_split)

    auc = roc_auc_score(y_test, probabilities)
    accuracy = accuracy_score(y_test, predictions)

    print(f"\n{name}")
    print("-" * 45)
    print(f"ROC-AUC : {auc:.4f}")
    print(f"Accuracy: {accuracy:.4f}")

    return {
        "comparison": name,
        "roc_auc": auc,
        "accuracy": accuracy
    }


# 4. Run both comparisons

print("\n========== TWO-SAMPLE CLASSIFIER EVALUATION ==========")

original_result = compare_datasets(
    X_train,
    X_reference,
    "Original vs Reference"
)

augmented_result = compare_datasets(
    X_augmented,
    X_reference,
    "Augmented vs Reference"
)


# 5. Save results

results = pd.DataFrame([
    original_result,
    augmented_result
])

results.to_csv(
    "data/evaluation/two_sample_classifier.csv",
    index=False
)

print("\n========== SUMMARY ==========")
print(results.round(4).to_string(index=False))

print("\nSaved: data/evaluation/two_sample_classifier.csv")
