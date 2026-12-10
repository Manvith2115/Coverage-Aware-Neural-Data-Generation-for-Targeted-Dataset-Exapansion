
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    confusion_matrix,
)

from src.data.inspector import detect_feature_types
from src.data.preprocessor import build_preprocessor


# 1. Load training features only
X = pd.read_csv("data/raw/biased_mixed_train.csv")

# Ground-truth labels are used ONLY for evaluation
y_true = pd.read_csv(
    "data/evaluation/train_ground_truth_labels.csv"
)["region_id"]

print("Dataset shape:", X.shape)

# 2. Detect numerical and categorical features
feature_types = detect_feature_types(X)

print("\nDetected feature types:")
print(feature_types)

# 3. Preprocess mixed data
preprocessor = build_preprocessor(feature_types)

X_processed = preprocessor.fit_transform(X)

print("\nProcessed shape:", X_processed.shape)

# 4. Discover clusters without using ground-truth labels
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

predicted_clusters = kmeans.fit_predict(X_processed)

# 5. Evaluate clustering against hidden labels
ari = adjusted_rand_score(y_true, predicted_clusters)

nmi = normalized_mutual_info_score(
    y_true,
    predicted_clusters
)

print("\nClustering evaluation:")
print("Adjusted Rand Index:", round(ari, 4))
print("Normalized Mutual Information:", round(nmi, 4))

# 6. Compare discovered cluster sizes
print("\nDiscovered cluster counts:")
print(pd.Series(predicted_clusters).value_counts().sort_index())

print("\nGround-truth region counts:")
print(y_true.value_counts().sort_index())

# 7. Inspect correspondence between actual and predicted groups
comparison = pd.crosstab(
    y_true,
    predicted_clusters,
    rownames=["Actual Region"],
    colnames=["Predicted Cluster"]
)

print("\nGround-truth vs predicted clusters:")
print(comparison)
