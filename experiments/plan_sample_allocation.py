
import os
import pandas as pd

from src.data.config_loader import load_config
from src.data.inspector import inspect_dataset
from src.data.preprocessor import build_preprocessor

from src.coverage.density_analyzer import analyze_density
from src.coverage.sample_allocator import (
    allocate_from_reference,
    allocate_from_training
)

from sklearn.cluster import KMeans

config = load_config()

# 1. Load training dataset


train_df = pd.read_csv(
    config["dataset"]["file_path"]
)

feature_types = inspect_dataset(
    train_df,
    config["dataset"]["features"]
)

numerical_features = feature_types["numerical_features"]
categorical_features = feature_types["categorical_features"]

feature_columns = numerical_features + categorical_features

# 2. Fit preprocessing and clustering on training data only
preprocessor = build_preprocessor(feature_types)

X_train = preprocessor.fit_transform(train_df)

kmeans = KMeans(
    n_clusters=config["coverage"]["n_clusters"],
    random_state=config["project"]["random_seed"],
    n_init=10
)

train_labels = kmeans.fit_predict(X_train)

# 3. Choose allocation strategy
mode = config["coverage"]["mode"]

if mode == "reference":

    reference_path = config["dataset"].get(
        "reference_file_path"
    )

    if not reference_path:
        raise ValueError(
            "Set dataset.reference_file_path for reference mode."
        )

    reference_df = pd.read_csv(reference_path)

    missing_columns = [
        column for column in feature_columns
        if column not in reference_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Reference dataset is missing columns: {missing_columns}"
        )

    X_reference = preprocessor.transform(
        reference_df[feature_columns]
    )

    reference_labels = kmeans.predict(X_reference)

    allocation = allocate_from_reference(
        train_labels=train_labels,
        reference_labels=reference_labels,
        n_clusters=kmeans.n_clusters
    )

elif mode == "training_only":

    total_budget = config["generation"]["total_budget"]

    # Estimate density of each training record
    densities, _ = analyze_density(
        X_train,
        bandwidth=0.5
    )

    density_by_cluster = {
        cluster_id: float(
            densities[train_labels == cluster_id].mean()
        )
        for cluster_id in range(kmeans.n_clusters)
    }

    allocation = allocate_from_training(
        train_labels=train_labels,
        n_clusters=kmeans.n_clusters,
        total_budget=total_budget,
        density_scores=density_by_cluster
    )

else:
    raise ValueError(
        f"Unsupported coverage mode: {mode}"
    )

# 4. Display allocation
print("\n========== AUTOMATIC SAMPLE ALLOCATION ==========")
print(allocation.to_string(index=False))

print(
    "\nTotal additional candidates:",
    allocation["additional_samples"].sum()
)

# 5. Save allocation
os.makedirs("data/evaluation", exist_ok=True)

allocation.to_csv(
    "data/evaluation/sample_allocation.csv",
    index=False
)

print("\nAllocation saved to data/evaluation/sample_allocation.csv")
