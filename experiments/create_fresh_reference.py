
import numpy as np
import pandas as pd
from pathlib import Path


# Independent random seed
FRESH_SEED = 20261210

FRESH_COUNTS = {
    0: 1000,
    1: 1000,
    2: 1000
}

rng = np.random.default_rng(FRESH_SEED)


def categorical_sample(choices, probabilities, size):
    return rng.choice(choices, size=size, p=probabilities)


def generate_region(region_id, n):

    if region_id == 0:
        age = np.clip(rng.normal(25, 4.0, n), 18, 36)
        education = categorical_sample(
            ["UG", "PG", "PhD"], [0.72, 0.25, 0.03], n
        )
        city = categorical_sample(
            ["Hyderabad", "Mumbai", "Delhi", "Chennai"],
            [0.48, 0.18, 0.20, 0.14], n
        )
        exp = np.clip(
            (age - 21) * 0.48 + rng.normal(0.8, 1.1, n),
            0, age - 18
        )
        base = 22000

    elif region_id == 1:
        age = np.clip(rng.normal(39, 5.0, n), 27, 55)
        education = categorical_sample(
            ["UG", "PG", "PhD"], [0.28, 0.62, 0.10], n
        )
        city = categorical_sample(
            ["Hyderabad", "Mumbai", "Delhi", "Chennai"],
            [0.22, 0.30, 0.28, 0.20], n
        )
        exp = np.clip(
            (age - 22) * 0.72 + rng.normal(0.5, 1.8, n),
            2, age - 18
        )
        base = 42000

    elif region_id == 2:
        age = np.clip(rng.normal(52, 5.0, n), 38, 67)
        education = categorical_sample(
            ["UG", "PG", "PhD"], [0.18, 0.55, 0.27], n
        )
        city = categorical_sample(
            ["Hyderabad", "Mumbai", "Delhi", "Chennai"],
            [0.18, 0.32, 0.30, 0.20], n
        )
        exp = np.clip(
            (age - 22) * 0.82 + rng.normal(0.2, 2.0, n),
            8, age - 18
        )
        base = 65000

    else:
        raise ValueError(f"Unknown region: {region_id}")

    education_bonus = np.select(
        [education == "UG", education == "PG", education == "PhD"],
        [0, 9000, 16000],
        default=0
    )

    city_bonus = np.select(
        [
            city == "Hyderabad",
            city == "Mumbai",
            city == "Delhi",
            city == "Chennai"
        ],
        [2500, 7000, 6000, 3000],
        default=0
    )

    income = (
        base + exp * 1500 + education_bonus + city_bonus
        + rng.normal(0, 4500, n)
    )
    income = np.clip(income, 15000, 180000)

    credit_score = (
        560 + exp * 2.0
        + (education == "PG") * 12
        + (education == "PhD") * 18
    )

    credit_score = np.clip(
        credit_score + rng.normal(0, 28, n),
        300, 850
    )

    age_int = np.rint(age).astype(int)
    exp = np.minimum(exp, age_int - 18)

    return pd.DataFrame({
        "Age": age_int,
        "Income": np.rint(income).astype(int),
        "City": city,
        "Education": education,
        "ExperienceYears": np.round(exp, 1),
        "CreditScore": np.rint(credit_score).astype(int)
    })


# Generate independent records
frames = []
labels = []

for region_id, count in FRESH_COUNTS.items():
    frames.append(generate_region(region_id, count))
    labels.extend([region_id] * count)

fresh_features = pd.concat(frames, ignore_index=True)
fresh_labels = np.asarray(labels)

# Shuffle records and labels together
order = rng.permutation(len(fresh_features))

fresh_features = (
    fresh_features.iloc[order].reset_index(drop=True)
)
fresh_labels = fresh_labels[order]

# Save
output_dir = Path("data/evaluation")
output_dir.mkdir(parents=True, exist_ok=True)

fresh_features.to_csv(
    output_dir / "fresh_reference_features.csv",
    index=False
)

pd.DataFrame({
    "region_id": fresh_labels
}).to_csv(
    output_dir / "fresh_reference_labels.csv",
    index=False
)

print("\n========== FRESH REFERENCE CREATED ==========")
print("Feature shape:", fresh_features.shape)
print("Label count:", len(fresh_labels))

print("\nRegion distribution:")
print(pd.Series(fresh_labels).value_counts().sort_index())

print("\nMissing values:", fresh_features.isna().sum().sum())

print(
    "\nExperience constraint:",
    (fresh_features["ExperienceYears"] <=
     fresh_features["Age"] - 18).all()
)

print("\nFiles saved successfully.")
