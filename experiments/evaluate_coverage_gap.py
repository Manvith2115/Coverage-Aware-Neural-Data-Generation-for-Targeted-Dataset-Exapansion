
import pandas as pd

from src.coverage.cluster_analyzer import analyze_coverage


def main():

    features = ["feature_1", "feature_2"]

    # Load training and reference datasets
    train_df = pd.read_csv("data/raw/biased_train.csv")
    reference_df = pd.read_csv(
        "data/evaluation/evaluation_reference.csv"
    )

    # Discover clusters using training data only
    clustered_train, _, kmeans = analyze_coverage(
        train_df,
        feature_columns=features,
        n_clusters=3
    )

    # Assign reference records to the learned clusters
    reference_labels = kmeans.predict(reference_df[features])

    # Calculate cluster proportions
    train_share = (
        clustered_train["cluster_id"]
        .value_counts(normalize=True)
    )

    reference_share = (
        pd.Series(reference_labels)
        .value_counts(normalize=True)
    )

    # Compare the distributions
    report = pd.DataFrame({
        "training_share": train_share,
        "reference_share": reference_share
    }).fillna(0)

    # Calculate positive coverage gaps
    report["coverage_gap"] = (
        report["reference_share"] - report["training_share"]
    ).clip(lower=0)

    # Convert proportions to percentages
    report = report * 100

    report = report.sort_values(
        "coverage_gap",
        ascending=False
    )

    print("\n========== COVERAGE GAP EVALUATION ==========")
    print(report.round(2))

    print("\nMost underrepresented cluster:",
          report.index[0])

    print("Largest coverage gap:",
          round(report.iloc[0]["coverage_gap"], 2), "%")

    report.to_csv(
        "experiments/coverage_gap_report.csv"
    )


if __name__ == "__main__":
    main()
