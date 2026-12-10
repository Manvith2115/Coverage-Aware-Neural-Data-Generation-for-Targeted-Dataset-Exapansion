
import pandas as pd
import matplotlib.pyplot as plt


def visualize_datasets():

    # Load both datasets
    train_df = pd.read_csv(
        "data/raw/biased_train.csv"
    )

    reference_df = pd.read_csv(
        "data/evaluation/evaluation_reference.csv"
    )

    # Create two plots side by side
    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 6)
    )

    # --------------------------------
    # Plot 1: Training dataset
    # --------------------------------

    axes[0].scatter(
        train_df["feature_1"],
        train_df["feature_2"],
        alpha=0.5,
        s=15
    )

    axes[0].set_title(
        "Biased Training Dataset (1000 records)"
    )

    axes[0].set_xlabel("Feature 1")
    axes[0].set_ylabel("Feature 2")
    axes[0].grid(alpha=0.3)

    # --------------------------------
    # Plot 2: Evaluation reference
    # --------------------------------

    scatter = axes[1].scatter(
        reference_df["feature_1"],
        reference_df["feature_2"],
        c=reference_df["region_id"],
        cmap="viridis",
        alpha=0.6,
        s=15
    )

    axes[1].set_title(
        "Balanced Evaluation Reference (900 records)"
    )

    axes[1].set_xlabel("Feature 1")
    axes[1].set_ylabel("Feature 2")
    axes[1].grid(alpha=0.3)

    # Add legend for reference groups
    legend = fig.colorbar(
        scatter,
        ax=axes[1]
    )

    legend.set_label("Region ID")

    plt.tight_layout()

    # Save visualization
    plt.savefig(
        "experiments/dataset_distribution.png",
        dpi=300
    )

    plt.show()


if __name__ == "__main__":
    visualize_datasets()
