
import pandas as pd
import matplotlib.pyplot as plt

from src.coverage.cluster_analyzer import analyze_coverage


def main():

    # Load only the training dataset
    df = pd.read_csv(
        "data/raw/biased_train.csv"
    )

    features = [
        "feature_1",
        "feature_2"
    ]

    # Run clustering-based coverage analysis
    clustered_data, report, model = analyze_coverage(
        df,
        feature_columns=features,
        n_clusters=3
    )

    # Display coverage report
    print("\n========== CLUSTER COVERAGE REPORT ==========")

    print(report)

    # Identify the least populated cluster
    least_populated = report["record_count"].idxmin()

    print(
        "\nLeast populated cluster:",
        least_populated
    )

    print(
        "Records in this cluster:",
        report.loc[least_populated, "record_count"]
    )

    # Visualize discovered clusters
    plt.figure(figsize=(9, 6))

    scatter = plt.scatter(
        clustered_data["feature_1"],
        clustered_data["feature_2"],
        c=clustered_data["cluster_id"],
        cmap="viridis",
        alpha=0.6,
        s=15
    )

    # Display cluster centers
    centers = model.cluster_centers_

    plt.scatter(
        centers[:, 0],
        centers[:, 1],
        marker="X",
        color="red",
        s=180,
        label="Cluster Centers"
    )

    plt.title("K-Means Clustering on Training Dataset")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")

    plt.colorbar(scatter, label="Discovered Cluster ID")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "experiments/kmeans_clusters.png",
        dpi=300
    )

    plt.show()


if __name__ == "__main__":
    main()
