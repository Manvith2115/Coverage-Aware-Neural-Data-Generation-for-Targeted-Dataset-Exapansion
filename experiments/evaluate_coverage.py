
import os
import pandas as pd
from sklearn.cluster import KMeans

from src.data.config_loader import load_config
from src.data.inspector import inspect_dataset
from src.data.preprocessor import build_preprocessor

from src.evaluation.coverage_evaluator import evaluate_coverage


# 1. Load configuration
config = load_config()

# 2. Load datasets
original_df = pd.read_csv(
    config["dataset"]["file_path"]
)

generated_df = pd.read_csv(
    "data/generated/mixed_cvae_samples.csv"
)

accepted_df = pd.read_csv(
    "data/generated/accepted_mixed_samples.csv"
)

# 3. Identify feature types
feature_types = inspect_dataset(
    original_df,
    config["dataset"]["features"]
)

numerical_features = feature_types["numerical_features"]
categorical_features = feature_types["categorical_features"]

# 4. Fit preprocessing ONLY on original data
preprocessor = build_preprocessor(feature_types)

X_original = preprocessor.fit_transform(original_df)

# 5. Fit K-Means ONLY on original data
n_clusters = config["coverage"]["n_clusters"]

kmeans = KMeans(
    n_clusters=n_clusters,
    random_state=config["project"]["random_seed"],
    n_init=10
)

kmeans.fit(X_original)

# 6. Get target cluster
target_cluster = config["generation"]["target_cluster"]

# 7. Evaluate coverage
os.makedirs("data/evaluation", exist_ok=True)

comparison_df, cluster_df = evaluate_coverage(
    original_df=original_df,
    generated_df=generated_df,
    accepted_df=accepted_df,
    preprocessor=preprocessor,
    kmeans=kmeans,
    numerical_features=numerical_features,
    categorical_features=categorical_features,
    target_cluster=target_cluster
)

print("\nEvaluation completed.")
print("Reports saved inside data/evaluation/")
