
import numpy as np
import pandas as pd


def _get_cluster_counts(labels, n_clusters):
    return (
        pd.Series(labels)
        .value_counts()
        .reindex(range(n_clusters), fill_value=0)
        .sort_index()
        .astype(int)
    )


def allocate_from_reference(
    train_labels,
    reference_labels,
    n_clusters
):
    """
    Allocate additional records so that the final cluster
    distribution approaches the reference distribution.

    Existing records are never removed.
    """

    train_counts = _get_cluster_counts(
        train_labels, n_clusters
    )

    reference_counts = _get_cluster_counts(
        reference_labels, n_clusters
    )

    if reference_counts.sum() == 0:
        raise ValueError("Reference dataset has no records.")

    reference_proportions = (
        reference_counts / reference_counts.sum()
    )

    # A cluster absent from the reference cannot be corrected
    # by adding records if it already exists in training data.
    impossible = [
        cluster_id
        for cluster_id in range(n_clusters)
        if reference_proportions.iloc[cluster_id] == 0
        and train_counts.iloc[cluster_id] > 0
    ]

    if impossible:
        raise ValueError(
            "Cannot match reference distribution by adding "
            f"samples only. Training has records in clusters "
            f"absent from reference: {impossible}"
        )

    ratios = [
        train_counts.iloc[i] / reference_proportions.iloc[i]
        for i in range(n_clusters)
        if reference_proportions.iloc[i] > 0
    ]

    # Smallest final dataset size that can accommodate all
    # existing records without removing any.
    final_size = int(np.ceil(max(ratios)))

    target_counts = np.ceil(
        reference_proportions.to_numpy() * final_size - 1e-12
    ).astype(int)

    additional_counts = target_counts - train_counts.to_numpy()

    allocation = pd.DataFrame({
        "cluster_id": range(n_clusters),
        "training_count": train_counts.to_numpy(),
        "reference_percentage": (
            reference_proportions.to_numpy() * 100
        ),
        "target_final_count": target_counts,
        "additional_samples": additional_counts
    })

    return allocation


def allocate_from_training(
    train_labels,
    n_clusters,
    total_budget,
    density_scores=None,
    population_weight=0.5,
    density_weight=0.5
):
    """
    Allocate a fixed generation budget using training data only.

    Higher priority is assigned to clusters with fewer records
    and/or lower density scores.

    density_scores:
        Optional dictionary {cluster_id: mean_density}.
        Lower density means higher priority.
    """

    if total_budget < 0:
        raise ValueError("total_budget cannot be negative.")

    if not np.isclose(
        population_weight + density_weight, 1.0
    ):
        raise ValueError(
            "Population and density weights must sum to 1."
        )

    counts = _get_cluster_counts(
        train_labels, n_clusters
    )

    if (counts == 0).any():
        raise ValueError(
            "At least one cluster has no training records. "
            "Handle empty clusters separately."
        )

    # Lower population -> higher priority
    population_priority = 1 / counts.astype(float)
    population_priority /= population_priority.max()

    # Lower density -> higher priority
    if density_scores is not None:
        densities = pd.Series({
            i: density_scores[i]
            for i in range(n_clusters)
        }, dtype=float)

        if not np.isfinite(densities).all():
            raise ValueError("Density scores must be finite.")

        if (densities < 0).any():
            raise ValueError("Density scores cannot be negative.")

        density_priority = 1 / (densities + 1e-12)
        density_priority /= density_priority.max()

    else:
        # Without density estimates, use population priority
        density_priority = population_priority.copy()

    priority = (
        population_weight * population_priority
        + density_weight * density_priority
    )

    probabilities = priority / priority.sum()

    # Largest-remainder method for integer allocations
    exact_allocations = probabilities * total_budget
    allocations = np.floor(exact_allocations).astype(int)

    remaining = total_budget - allocations.sum()

    fractional_parts = (
        exact_allocations - allocations
    )

    order = np.argsort(-fractional_parts.to_numpy())

    for index in order[:remaining]:
        allocations.iloc[index] += 1

    return pd.DataFrame({
        "cluster_id": range(n_clusters),
        "training_count": counts.to_numpy(),
        "priority_score": priority.to_numpy(),
        "additional_samples": allocations.to_numpy()
    })
