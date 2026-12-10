
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans


def filter_generated_samples(
    training_df,
    generated_df,
    feature_columns,
    target_cluster=2,
    distance_quantile=0.95
):
    """
    Filter generated samples using cluster membership
    and distance from the target cluster centroid.
    """

    X_train = training_df[feature_columns].to_numpy()
    X_generated = generated_df[feature_columns].to_numpy()

    # Refit the same deterministic K-Means baseline
    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    train_labels = kmeans.fit_predict(X_train)

    # Identify original records in the target cluster
    target_mask = train_labels == target_cluster

    target_training = X_train[target_mask]

    # Calculate centroid of target cluster
    centroid = kmeans.cluster_centers_[target_cluster]

    # Calculate original target-cluster distances
    training_distances = np.linalg.norm(
        target_training - centroid,
        axis=1
    )

    # Establish distance threshold
    threshold = np.quantile(
        training_distances,
        distance_quantile
    )

    # Assign generated samples to discovered clusters
    generated_labels = kmeans.predict(X_generated)

    # Calculate generated sample distances
    generated_distances = np.linalg.norm(
        X_generated - centroid,
        axis=1
    )

    # Apply both checks
    membership_valid = generated_labels == target_cluster
    distance_valid = generated_distances <= threshold

    accepted_mask = membership_valid & distance_valid

    # Keep original candidate data and add evaluation columns
    result = generated_df.copy()

    result["predicted_cluster"] = generated_labels
    result["centroid_distance"] = generated_distances
    result["membership_valid"] = membership_valid
    result["distance_valid"] = distance_valid
    result["accepted"] = accepted_mask

    accepted = result[result["accepted"]].copy()
    rejected = result[~result["accepted"]].copy()

    return accepted, rejected, threshold, result
