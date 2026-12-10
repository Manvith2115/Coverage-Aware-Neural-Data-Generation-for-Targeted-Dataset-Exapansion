
from pathlib import Path

import numpy as np
import pandas as pd


def generate_cluster(rng, center, count, std=0.8):
    """
    Generate points around a specified center
    using a Gaussian distribution.
    """

    return rng.normal(
        loc=center,
        scale=std,
        size=(count, 2)
    )


def create_datasets():

    rng = np.random.default_rng(42)

    # Three naturally occurring groups
    cluster_centers = {
        0: [-4, 0],
        1: [0, 4],
        2: [4, 0]
    }

    # Deliberately imbalanced training dataset
    training_counts = {
        0: 700,
        1: 250,
        2: 50
    }

    # Balanced independent evaluation dataset
    evaluation_counts = {
        0: 300,
        1: 300,
        2: 300
    }

    training_data = []
    evaluation_data = []

    for region_id, center in cluster_centers.items():

        # Generate training records
        train_points = generate_cluster(
            rng,
            center,
            training_counts[region_id]
        )

        training_data.append(train_points)

        # Generate independent evaluation records
        evaluation_points = generate_cluster(
            rng,
            center,
            evaluation_counts[region_id]
        )

        evaluation_data.append(
            np.column_stack([
                evaluation_points,
                np.full(
                    evaluation_counts[region_id],
                    region_id
                )
            ])
        )

    # Combine records from all groups
    training_data = np.vstack(training_data)

    evaluation_data = np.vstack(evaluation_data)

    # Create DataFrames
    train_df = pd.DataFrame(
        training_data,
        columns=["feature_1", "feature_2"]
    )

    reference_df = pd.DataFrame(
        evaluation_data,
        columns=["feature_1", "feature_2", "region_id"]
    )

    reference_df["region_id"] = (
        reference_df["region_id"].astype(int)
    )

    # Shuffle both datasets
    train_df = train_df.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    reference_df = reference_df.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    # Save datasets
    raw_directory = Path("data/raw")
    evaluation_directory = Path("data/evaluation")

    raw_directory.mkdir(parents=True, exist_ok=True)
    evaluation_directory.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(
        raw_directory / "biased_train.csv",
        index=False
    )

    reference_df.to_csv(
        evaluation_directory / "evaluation_reference.csv",
        index=False
    )

    print("Synthetic datasets created successfully!")

    print("\nTraining dataset:")
    print(train_df.shape)

    print("\nEvaluation reference:")
    print(reference_df.shape)

    print("\nTraining distribution:")
    print(training_counts)

    print("\nEvaluation distribution:")
    print(evaluation_counts)


if __name__ == "__main__":
    create_datasets()
