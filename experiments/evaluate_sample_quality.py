
import pandas as pd
from sklearn.cluster import KMeans

from src.evaluation.sample_quality import (
    calculate_diversity,
    calculate_novelty
)

from src.evaluation.sample_quality import (
    calculate_diversity,
    calculate_novelty,
    calculate_distribution_similarity,
    calculate_correlation_difference
)


# 1. Load datasets
train_df = pd.read_csv("data/raw/biased_train.csv")
generated_df = pd.read_csv("data/generated/accepted_cluster2.csv")

feature_columns = ["feature_1", "feature_2"]

X_train = train_df[feature_columns].values
X_generated = generated_df[feature_columns].values

# 2. Recreate the original clustering model
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

train_labels = kmeans.fit_predict(X_train)

# 3. Extract original samples from target cluster
target_cluster = 2
real_target_samples = X_train[train_labels == target_cluster]

if len(real_target_samples) < 2:
    raise ValueError("Not enough original target-cluster samples.")

if len(X_generated) < 2:
    raise ValueError("Not enough generated samples.")

print("Original target samples:", len(real_target_samples))
print("Generated samples:", len(X_generated))

# 4. Calculate diversity
diversity = calculate_diversity(
    real_target_samples,
    X_generated
)

# 5. Calculate novelty
novelty = calculate_novelty(
    real_target_samples,
    X_generated
)

# 6. Display results
print("\n========== DIVERSITY ==========")

for metric, value in diversity.items():
    print(f"{metric}: {value:.4f}")

print("\n========== NOVELTY ==========")

for metric, value in novelty.items():
    print(f"{metric}: {value:.4f}")


# 7. Calculate distribution similarity
distribution = calculate_distribution_similarity(
    real_target_samples,
    X_generated
)


correlation = calculate_correlation_difference(
    real_target_samples,
    X_generated
)

print("\n========== CORRELATION ==========")
print("Mean correlation difference:",
      round(correlation["mean_correlation_difference"], 4))


print("\n========== DISTRIBUTION SIMILARITY ==========")

for metric, value in distribution.items():
    print(f"{metric}: {value:.4f}")