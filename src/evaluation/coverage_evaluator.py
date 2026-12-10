
import numpy as np
import pandas as pd


def calculate_normalized_entropy(cluster_counts):
    """
    Calculate normalized entropy of cluster distribution.

    1.0 = perfectly balanced cluster distribution
    0.0 = all records belong to one cluster
    """

    counts = np.asarray(cluster_counts, dtype=float)
    total = counts.sum()

    if total == 0 or len(counts) <= 1:
        return 0.0

    probabilities = counts / total
    probabilities = probabilities[probabilities > 0]

    entropy = -np.sum(probabilities * np.log(probabilities))
    maximum_entropy = np.log(len(counts))

    return float(entropy / maximum_entropy)


def calculate_distribution_metrics(cluster_labels, n_clusters):
    counts = (
        pd.Series(cluster_labels)
        .value_counts()
        .reindex(range(n_clusters), fill_value=0)
        .sort_index()
    )

    percentages = counts / counts.sum() * 100

    entropy = calculate_normalized_entropy(counts)

    mean_count = counts.mean()

    coefficient_of_variation = (
        counts.std(ddof=0) / mean_count
        if mean_count > 0 else 0.0
    )

    return {
        "cluster_counts": counts,
        "cluster_percentages": percentages,
        "normalized_entropy": entropy,
        "coefficient_of_variation": float(
            coefficient_of_variation
        )
    }


def evaluate_coverage(
    original_df,
    generated_df,
    accepted_df,
    preprocessor,
    kmeans,
    numerical_features,
    categorical_features,
    target_cluster
):
    """
    Compare original data, all generated candidates,
    and filtered generated data using fixed cluster boundaries.
    """

    feature_columns = (
        numerical_features + categorical_features
    )

    original = original_df[feature_columns].copy()
    generated = generated_df[feature_columns].copy()
    accepted = accepted_df[feature_columns].copy()

    datasets = {
        "Original": original,
        "Original + All Generated": pd.concat(
            [original, generated], ignore_index=True
        ),
        "Original + Accepted": pd.concat(
            [original, accepted], ignore_index=True
        )
    }

    results = {}
    cluster_details = {}

    for dataset_name, dataset in datasets.items():

        transformed = preprocessor.transform(dataset)
        labels = kmeans.predict(transformed)

        metrics = calculate_distribution_metrics(
            labels,
            kmeans.n_clusters
        )

        target_count = int(
            metrics["cluster_counts"].iloc[target_cluster]
        )

        results[dataset_name] = {
            "total_records": len(dataset),
            "target_cluster_count": target_count,
            "target_cluster_percentage": float(
                metrics["cluster_percentages"].iloc[target_cluster]
            ),
            "normalized_entropy": metrics["normalized_entropy"],
            "coefficient_of_variation":
                metrics["coefficient_of_variation"]
        }

        for cluster_id in range(kmeans.n_clusters):
            cluster_details.setdefault(
                cluster_id, {}
            )

            cluster_details[cluster_id][dataset_name] = {
                "count": int(
                    metrics["cluster_counts"].iloc[cluster_id]
                ),
                "percentage": float(
                    metrics["cluster_percentages"].iloc[cluster_id]
                )
            }

    comparison_df = pd.DataFrame(results).T
    comparison_df.index.name = "dataset"

    print("\n========== COVERAGE COMPARISON ==========")
    print(comparison_df.round(4))

    print("\n========== CLUSTER-WISE DISTRIBUTION ==========")

    rows = []

    for cluster_id, datasets_info in cluster_details.items():
        row = {"cluster_id": cluster_id}

        for dataset_name, values in datasets_info.items():
            row[f"{dataset_name} count"] = values["count"]
            row[f"{dataset_name} %"] = round(
                values["percentage"], 2
            )

        rows.append(row)

    cluster_df = pd.DataFrame(rows)
    print(cluster_df.to_string(index=False))

    original_entropy = results["Original"]["normalized_entropy"]

    print("\n========== ENTROPY CHANGE ==========")

    for dataset_name in [
        "Original + All Generated",
        "Original + Accepted"
    ]:
        new_entropy = results[dataset_name]["normalized_entropy"]
        change = new_entropy - original_entropy

        print(
            f"{dataset_name}: "
            f"{change:+.4f} "
            f"({'improved' if change > 0 else 'decreased' if change < 0 else 'unchanged'})"
        )

    comparison_df.to_csv(
        "data/evaluation/coverage_comparison.csv"
    )

    cluster_df.to_csv(
        "data/evaluation/cluster_distribution.csv",
        index=False
    )

    return comparison_df, cluster_df
