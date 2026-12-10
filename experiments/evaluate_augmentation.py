
import pandas as pd

from src.coverage.cluster_analyzer import analyze_coverage


def main():

    features = ["feature_1", "feature_2"]

    # Load original training data and accepted candidates
    train_df = pd.read_csv("data/raw/biased_train.csv")

    accepted_df = pd.read_csv(
        "data/generated/accepted_cluster2.csv"
    )

    reference_df = pd.read_csv(
        "data/evaluation/evaluation_reference.csv"
    )

    # Fit K-Means ONLY on original training data
    clustered_train, _, kmeans = analyze_coverage(
        train_df,
        feature_columns=features,
        n_clusters=3
    )

    # Assign cluster IDs using the same fitted model
    train_labels = clustered_train["cluster_id"]

    accepted_labels = kmeans.predict(
        accepted_df[features]
    )

    reference_labels = kmeans.predict(
        reference_df[features]
    )

    # Combine original and accepted records
    augmented_df = pd.concat(
        [
            train_df[features],
            accepted_df[features]
        ],
        ignore_index=True
    )

    augmented_labels = pd.concat(
        [
            train_labels.reset_index(drop=True),
            pd.Series(accepted_labels)
        ],
        ignore_index=True
    )

    # Calculate cluster proportions
    original_share = train_labels.value_counts(
        normalize=True
    )

    augmented_share = augmented_labels.value_counts(
        normalize=True
    )

    reference_share = pd.Series(
        reference_labels
    ).value_counts(normalize=True)

    # Build comparison report
    report = pd.DataFrame({
        "original_count": train_labels.value_counts(),
        "augmented_count": augmented_labels.value_counts(),
        "reference_share": reference_share,
        "original_share": original_share,
        "augmented_share": augmented_share
    }).fillna(0)

    # Calculate positive gaps
    report["original_gap"] = (
        report["reference_share"] -
        report["original_share"]
    ).clip(lower=0)

    report["augmented_gap"] = (
        report["reference_share"] -
        report["augmented_share"]
    ).clip(lower=0)

    # Convert proportions to percentages
    percentage_columns = [
        "reference_share",
        "original_share",
        "augmented_share",
        "original_gap",
        "augmented_gap"
    ]

    report[percentage_columns] *= 100

    print("\n========== AUGMENTATION RESULTS ==========")

    print("Original records:", len(train_df))
    print("Accepted generated records:", len(accepted_df))
    print("Augmented records:", len(augmented_df))

    print("\n========== COVERAGE COMPARISON ==========")
    print(report.round(2))

    print("\n========== TARGET CLUSTER ==========")

    print(
        "Original Cluster 2 records:",
        int((train_labels == 2).sum())
    )

    print(
        "Augmented Cluster 2 records:",
        int((augmented_labels == 2).sum())
    )

    print(
        "\nOriginal Cluster 2 share:",
        round(original_share.get(2, 0) * 100, 2), "%"
    )

    print(
        "Augmented Cluster 2 share:",
        round(augmented_share.get(2, 0) * 100, 2), "%"
    )

    print("\n========== COVERAGE GAP REDUCTION ==========")

    original_total_gap = report["original_gap"].sum()
    augmented_total_gap = report["augmented_gap"].sum()

    print("Original total gap:", round(original_total_gap, 2), "%")
    print("Augmented total gap:", round(augmented_total_gap, 2), "%")

    if original_total_gap > 0:
        reduction = (
            (original_total_gap - augmented_total_gap)
            / original_total_gap
        ) * 100

        print("Gap reduction:", round(reduction, 2), "%")

    # Save augmented dataset and report
    augmented_df.to_csv(
        "data/generated/augmented_train.csv",
        index=False
    )

    report.to_csv(
        "experiments/augmentation_report.csv"
    )

    print("\nAugmentation evaluation completed!")


if __name__ == "__main__":
    main()
