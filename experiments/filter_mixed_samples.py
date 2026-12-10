
import os
import pandas as pd

from src.data.config_loader import load_config
from src.data.inspector import inspect_dataset

from src.filtering.mixed_sample_filter import (
    filter_mixed_samples
)


# ==================================================
# 1. LOAD DATA
# ==================================================

config = load_config()

reference_df = pd.read_csv(
    config["dataset"]["file_path"]
)

generated_path = "data/generated/mixed_cvae_samples.csv"

generated_df = pd.read_csv(generated_path)


# ==================================================
# 2. DETECT FEATURE TYPES
# ==================================================

feature_types = inspect_dataset(
    reference_df,
    config["dataset"]["features"]
)

numerical_features = feature_types["numerical_features"]
categorical_features = feature_types["categorical_features"]

print("\nNumerical features:", numerical_features)
print("Categorical features:", categorical_features)


# ==================================================
# 3. DEFINE DOMAIN CONSTRAINTS
# ==================================================

# These are the known rules of our controlled synthetic
# experiment. They are not inferred from training min/max.

numeric_ranges = {
    "Age": (18, 67),
    "Income": (15000, 180000),
    "ExperienceYears": (0, 49),
    "CreditScore": (300, 850)
}

categorical_allowed = {
    "City": {
        "Hyderabad",
        "Mumbai",
        "Delhi",
        "Chennai"
    },
    "Education": {
        "UG",
        "PG",
        "PhD"
    }
}

# Relational constraint:
# ExperienceYears must not exceed Age - 18.
row_constraints = {
    "ExperienceYears <= Age - 18": (
        lambda row: (
            float(row["ExperienceYears"])
            <= float(row["Age"]) - 18
        )
    )
}


# ==================================================
# 4. APPLY FILTERING
# ==================================================

accepted_df, rejected_df, summary = filter_mixed_samples(
    generated_df=generated_df,
    reference_df=reference_df,
    numerical_features=numerical_features,
    categorical_features=categorical_features,
    target_cluster=None,
    numeric_ranges=numeric_ranges,
    categorical_allowed=categorical_allowed,
    row_constraints=row_constraints
)


# ==================================================
# 5. DISPLAY RESULTS
# ==================================================

print("\n========== FILTERING RESULTS ==========")

for key, value in summary.items():

    if key != "rejection_reason_counts":
        print(f"{key}: {value}")

print("\n========== REJECTION REASONS ==========")

for reason, count in summary["rejection_reason_counts"].items():
    print(f"{reason}: {count}")


print("\n========== ACCEPTED SAMPLES ==========")
print(accepted_df.head(10))

print("\n========== REJECTED SAMPLES ==========")

if len(rejected_df) > 0:
    print(
        rejected_df[
            list(generated_df.columns) + ["rejection_reasons"]
        ].head(20)
    )
else:
    print("No rejected samples.")


# ==================================================
# 6. SAVE RESULTS
# ==================================================

os.makedirs("data/generated", exist_ok=True)

accepted_path = "data/generated/accepted_mixed_samples.csv"
rejected_path = "data/generated/rejected_mixed_samples.csv"
summary_path = "data/evaluation/filtering_summary.csv"

accepted_df.to_csv(
    accepted_path,
    index=False
)

rejected_df.to_csv(
    rejected_path,
    index=False
)

# Save a compact summary separately.
summary_df = pd.DataFrame([
    {
        "total_candidates": summary["total_candidates"],
        "accepted": summary["accepted"],
        "rejected": summary["rejected"],
        "acceptance_rate": summary["acceptance_rate"]
    }
])

summary_df.to_csv(
    summary_path,
    index=False
)

print("\n========== FILES SAVED ==========")
print("Accepted:", accepted_path)
print("Rejected:", rejected_path)
print("Summary:", summary_path)
