
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.coverage.cluster_analyzer import analyze_coverage
from src.coverage.density_analyzer import analyze_density


def main():

    # Load only the training dataset
    df = pd.read_csv(
        "data/raw/biased_train.csv"
    )

    features = [
        "feature_1",
        "feature_2"
    ]

    # Step 1: Identify clusters using K-Means
    clustered_data, cluster_report, _ = analyze_coverage(
        df,
        feature_columns=features,
        n_clusters=3
    )

    # Step 2: Estimate density using KDE
    density_data, kde = analyze_density(
        clustered_data,
        feature_columns=features,
        bandwidth=0.5
    )

    # Step 3: Calculate density statistics
    density_report = (
        density_data
        .groupby("cluster_id")["estimated_density"]
        .agg(["mean", "median", "min", "max"])
    )

    print("\n========== CLUSTER POPULATION ==========")
    print(cluster_report)

    print("\n========== CLUSTER DENSITY ==========")
    print(density_report)

    # Step 4: Create a grid over the feature space
    x_min = df["feature_1"].min() - 1
    x_max = df["feature_1"].max() + 1

    y_min = df["feature_2"].min() - 1
    y_max = df["feature_2"].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 150),
        np.linspace(y_min, y_max, 150)
    )

    grid = np.column_stack([
        xx.ravel(),
        yy.ravel()
    ])

    # Step 5: Estimate density at every grid location
    log_density = kde.score_samples(grid)

    density_grid = np.exp(log_density).reshape(xx.shape)

    # Step 6: Visualize density and training records
    plt.figure(figsize=(10, 7))

    contour = plt.contourf(
        xx,
        yy,
        density_grid,
        levels=20,
        cmap="viridis"
    )

    plt.scatter(
        df["feature_1"],
        df["feature_2"],
        s=8,
        color="white",
        alpha=0.45,
        label="Training records"
    )

    plt.colorbar(
        contour,
        label="Estimated density"
    )

    plt.title("KDE Density Estimation")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        "experiments/kde_density.png",
        dpi=300
    )

    plt.show()


if __name__ == "__main__":
    main()
