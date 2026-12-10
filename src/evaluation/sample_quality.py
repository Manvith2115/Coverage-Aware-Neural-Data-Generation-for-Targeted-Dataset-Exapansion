
import numpy as np
from scipy.spatial.distance import cdist

from scipy.stats import wasserstein_distance


def calculate_distribution_similarity(real_samples, generated_samples):
    """
    Calculate Wasserstein distance independently
    for each feature.
    """

    results = {}

    for feature_index in range(real_samples.shape[1]):
        distance = wasserstein_distance(
            real_samples[:, feature_index],
            generated_samples[:, feature_index]
        )

        results[f"feature_{feature_index + 1}_wasserstein"] = distance

    return results


def calculate_correlation_difference(real_samples, generated_samples):
    real_corr = np.corrcoef(real_samples, rowvar=False)
    generated_corr = np.corrcoef(generated_samples, rowvar=False)

    difference = np.abs(real_corr - generated_corr)

    return {
        "real_correlation": real_corr,
        "generated_correlation": generated_corr,
        "mean_correlation_difference": np.mean(difference)
    }



def calculate_diversity(real_samples, generated_samples):
    """
    Compare average pairwise distances within real and generated samples.
    Higher distance indicates greater spread.
    """
    real_distances = cdist(real_samples, real_samples)
    generated_distances = cdist(generated_samples, generated_samples)

    # Exclude self-distances (the diagonal)
    real_distances = real_distances[
        np.triu_indices(len(real_samples), k=1)
    ]

    generated_distances = generated_distances[
        np.triu_indices(len(generated_samples), k=1)
    ]

    return {
        "real_mean_pairwise_distance": np.mean(real_distances),
        "generated_mean_pairwise_distance": np.mean(generated_distances)
    }


def calculate_novelty(real_samples, generated_samples):
    """
    Measure how far generated samples are from their nearest
    original real training sample.

    Also calculate real-data leave-one-out nearest-neighbour
    distances as a comparison baseline.
    """
    generated_to_real = cdist(generated_samples, real_samples)
    generated_nearest = np.min(generated_to_real, axis=1)

    real_to_real = cdist(real_samples, real_samples)
    np.fill_diagonal(real_to_real, np.inf)
    real_nearest = np.min(real_to_real, axis=1)

    return {
        "generated_mean_nearest_distance": np.mean(generated_nearest),
        "real_mean_nearest_distance": np.mean(real_nearest),
        "generated_median_nearest_distance": np.median(generated_nearest),
        "real_median_nearest_distance": np.median(real_nearest)
    }
