
import pandas as pd

from src.filtering.sample_filter import filter_generated_samples


def main():

    # Load original training data
    training_df = pd.read_csv(
        "data/raw/biased_train.csv"
    )

    # Load CVAE candidates
    generated_df = pd.read_csv(
        "data/generated/cvae_cluster2.csv"
    )

    features = ["feature_1", "feature_2"]

    # Filter candidates
    accepted, rejected, threshold, result = (
        filter_generated_samples(
            training_df=training_df,
            generated_df=generated_df,
            feature_columns=features,
            target_cluster=2,
            distance_quantile=0.95
        )
    )

    print("\n========== FILTERING RESULTS ==========")

    print("Total candidates:", len(generated_df))
    print("Accepted samples:", len(accepted))
    print("Rejected samples:", len(rejected))

    print(
        "Acceptance rate:",
        round(len(accepted) / len(generated_df) * 100, 2),
        "%"
    )

    print("\nDistance threshold:", round(threshold, 4))

    print("\n========== REJECTION REASONS ==========")

    print(
        "Wrong cluster:",
        int((~result["membership_valid"]).sum())
    )

    print(
        "Outside distance threshold:",
        int((~result["distance_valid"]).sum())
    )

    print("\n========== ACCEPTED SAMPLE PREVIEW ==========")
    print(accepted.head())

    # Save results
    accepted.to_csv(
        "data/generated/accepted_cluster2.csv",
        index=False
    )

    rejected.to_csv(
        "data/generated/rejected_cluster2.csv",
        index=False
    )

    print("\nFiltering completed!")


if __name__ == "__main__":
    main()
