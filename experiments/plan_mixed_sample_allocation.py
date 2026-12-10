
import pandas as pd
from sklearn.cluster import KMeans

from src.data.inspector import detect_feature_types
from src.data.preprocessor import build_preprocessor
from src.coverage.sample_allocator import allocate_from_reference


# --------------------------------------------------
# 1. Load training and reference FEATURES
# --------------------------------------------------

train_df = pd.read_csv(
    "data/raw/biased_mixed_train.csv"
)

reference_df = pd.read_csv(
    "data/evaluation/reference_mixed_features.csv"
)

# Ensure both datasets have identical feature columns.
if list(train_df.columns) != list(reference_df.columns):
    raise ValueError(
        "Training and reference feature columns do not match."
    )

print("Training shape:", train_df.shape)
print("Reference shape:", reference_df.shape)


# --------------------------------------------------
# 2. Detect feature types using training data
# --------------------------------------------------

feature_types = detect_feature_types(train_df)

print("\nFeature types:")
print(feature_types)


# --------------------------------------------------
# 3. Fit preprocessing ONLY on training data
# --------------------------------------------------

preprocessor = build_preprocessor(feature_types)

X_train = preprocessor.fit_transform(train_df)

# Transform reference data using the same fitted preprocessor.
X_reference = preprocessor.transform(reference_df)


# --------------------------------------------------
# 4. Fit K-Means ONLY on training data
# --------------------------------------------------

n_clusters = 3

kmeans = KMeans(
    n_clusters=n_clusters,
    random_state=42,
    n_init=10
)

train_labels = kmeans.fit_predict(X_train)

# Predict reference cluster assignments.
reference_labels = kmeans.predict(X_reference)


# --------------------------------------------------
# 5. Display discovered distributions
# --------------------------------------------------

train_counts = (
    pd.Series(train_labels)
    .value_counts()
    .sort_index()
)

reference_counts = (
    pd.Series(reference_labels)
    .value_counts()
    .sort_index()
)

print("\nTraining cluster counts:")
print(train_counts)

print("\nReference cluster counts:")
print(reference_counts)


# --------------------------------------------------
# 6. Calculate augmentation requirements
# --------------------------------------------------

allocation = allocate_from_reference(
    train_labels=train_labels,
    reference_labels=reference_labels,
    n_clusters=n_clusters
)

print("\nRecommended sample allocation:")
print(allocation.to_string(index=False))

print(
    "\nTotal additional samples:",
    int(allocation["additional_samples"].sum())
)


# --------------------------------------------------
# 7. Save allocation
# --------------------------------------------------

output_path = "data/evaluation/sample_allocation.csv"

allocation.to_csv(output_path, index=False)

print("\nAllocation saved to:", output_path)
