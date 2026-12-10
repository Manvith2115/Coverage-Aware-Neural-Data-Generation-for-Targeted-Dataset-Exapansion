"""Create a controlled mixed-tabular dataset for coverage-aware augmentation.

The region_id labels are ground truth for evaluation ONLY. They are deliberately
written to separate files and are not included in the training feature CSV.
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
TRAIN_COUNTS = {0: 2100, 1: 750, 2: 150}  # 70%, 25%, 5%
REFERENCE_COUNTS = {0: 1000, 1: 1000, 2: 1000}  # illustrative balanced target

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
EVAL_DIR = ROOT / "data" / "evaluation"


def categorical_sample(rng, choices, probabilities, size):
    return rng.choice(choices, size=size, p=probabilities)


def generate_region(rng, region_id: int, n: int) -> pd.DataFrame:
    """Generate one coherent feature group. Labels are returned separately."""
    if region_id == 0:
        # Early-career profile
        age = np.clip(rng.normal(25, 4.0, n), 18, 36)
        education = categorical_sample(rng, ["UG", "PG", "PhD"], [0.72, 0.25, 0.03], n)
        city = categorical_sample(rng, ["Hyderabad", "Mumbai", "Delhi", "Chennai"], [0.48, 0.18, 0.20, 0.14], n)
        exp = np.clip((age - 21) * 0.48 + rng.normal(0.8, 1.1, n), 0, age - 18)
        base = 22000
    elif region_id == 1:
        # Established mid-career profile
        age = np.clip(rng.normal(39, 5.0, n), 27, 55)
        education = categorical_sample(rng, ["UG", "PG", "PhD"], [0.28, 0.62, 0.10], n)
        city = categorical_sample(rng, ["Hyderabad", "Mumbai", "Delhi", "Chennai"], [0.22, 0.30, 0.28, 0.20], n)
        exp = np.clip((age - 22) * 0.72 + rng.normal(0.5, 1.8, n), 2, age - 18)
        base = 42000
    elif region_id == 2:
        # Senior / specialist profile
        age = np.clip(rng.normal(52, 5.0, n), 38, 67)
        education = categorical_sample(rng, ["UG", "PG", "PhD"], [0.18, 0.55, 0.27], n)
        city = categorical_sample(rng, ["Hyderabad", "Mumbai", "Delhi", "Chennai"], [0.18, 0.32, 0.30, 0.20], n)
        exp = np.clip((age - 22) * 0.82 + rng.normal(0.2, 2.0, n), 8, age - 18)
        base = 65000
    else:
        raise ValueError(f"Unknown region_id: {region_id}")

    education_bonus = np.select(
        [education == "UG", education == "PG", education == "PhD"],
        [0, 9000, 16000],
        default=0,
    )
    city_bonus = np.select(
        [city == "Hyderabad", city == "Mumbai", city == "Delhi", city == "Chennai"],
        [2500, 7000, 6000, 3000],
        default=0,
    )
    income = base + exp * 1500 + education_bonus + city_bonus + rng.normal(0, 4500, n)
    income = np.clip(income, 15000, 180000)

    # Additional numerical feature correlated with experience and income.
    credit_score = 560 + exp * 2.0 + (education == "PG") * 12 + (education == "PhD") * 18
    credit_score = np.clip(credit_score + rng.normal(0, 28, n), 300, 850)

    # Round age first, then enforce the experience-age relationship against
    # the rounded age that will actually be written to the CSV.
    age_int = np.rint(age).astype(int)
    exp = np.minimum(exp, age_int - 18)

    # Round numeric values for realistic tabular data.
    return pd.DataFrame({
        "Age": age_int,
        "Income": np.rint(income).astype(int),
        "City": city,
        "Education": education,
        "ExperienceYears": np.round(exp, 1),
        "CreditScore": np.rint(credit_score).astype(int),
    })


def build_split(rng, counts):
    frames, labels = [], []
    for region_id, count in counts.items():
        frames.append(generate_region(rng, region_id, count))
        labels.extend([region_id] * count)
    data = pd.concat(frames, ignore_index=True)
    labels = np.asarray(labels, dtype=np.int64)
    order = rng.permutation(len(data))
    return data.iloc[order].reset_index(drop=True), labels[order]


def main():
    rng = np.random.default_rng(SEED)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    train_features, train_labels = build_split(rng, TRAIN_COUNTS)
    ref_features, ref_labels = build_split(rng, REFERENCE_COUNTS)

    train_path = RAW_DIR / "biased_mixed_train.csv"
    ref_path = EVAL_DIR / "reference_mixed_features.csv"
    train_labels_path = EVAL_DIR / "train_ground_truth_labels.csv"
    ref_labels_path = EVAL_DIR / "reference_ground_truth_labels.csv"

    # The model receives ONLY this feature file. No region_id column exists here.
    train_features.to_csv(train_path, index=False)
    # Reference features are reserved for evaluation; don't feed them to detector/trainer.
    ref_features.to_csv(ref_path, index=False)
    # Labels are isolated in evaluation-only files.
    pd.DataFrame({"region_id": train_labels}).to_csv(train_labels_path, index=False)
    pd.DataFrame({"region_id": ref_labels}).to_csv(ref_labels_path, index=False)

    print("Created controlled mixed-tabular experiment data.")
    print(f"Training features: {train_path} | shape={train_features.shape}")
    print(f"Reference features (evaluation only): {ref_path} | shape={ref_features.shape}")
    print(f"Training labels (evaluation only): {train_labels_path}")
    print(f"Reference labels (evaluation only): {ref_labels_path}")
    print("\nTraining ground-truth region counts:")
    print(pd.Series(train_labels).value_counts().sort_index().rename("count"))
    print("\nReference ground-truth region counts:")
    print(pd.Series(ref_labels).value_counts().sort_index().rename("count"))
    print("\nFeature dtypes:")
    print(train_features.dtypes)
    print("\nMissing values:", int(train_features.isna().sum().sum()))
    print("Constraint check: ExperienceYears <= Age - 18:",
          bool((train_features["ExperienceYears"] <= train_features["Age"] - 18 + 1e-9).all()))
    print("Income range:", int(train_features["Income"].min()), "to", int(train_features["Income"].max()))


if __name__ == "__main__":
    main()
