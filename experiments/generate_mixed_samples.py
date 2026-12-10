
import os
import numpy as np
import pandas as pd
import torch

from src.data.config_loader import load_config
from src.generation.mixed_cvae import MixedTabularVAE
from src.coverage.sample_allocator import allocate_from_reference




# ==================================================
# 1. SETUP
# ==================================================

SEED = 42
BATCH_SIZE = 256

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Generation device:", device)

config = load_config()


# ==================================================
# 2. LOAD TRAINING AND REFERENCE DATA
# ==================================================

train_path = config["dataset"]["file_path"]

reference_path = config["dataset"]["reference_file_path"]

train_df = pd.read_csv(train_path)
reference_df = pd.read_csv(reference_path)

print("\nTraining dataset:", train_df.shape)
print("Reference dataset:", reference_df.shape)


# ==================================================
# 3. LOAD THE EXACT TRAINED CHECKPOINT
# ==================================================

checkpoint_path = "models/mixed_cvae.pt"

if not os.path.exists(checkpoint_path):
    raise FileNotFoundError(
        f"Checkpoint not found: {checkpoint_path}"
    )

# Only load checkpoints created by you and trusted.
checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=False
)

required_objects = [
    "encoder",
    "preprocessor",
    "kmeans",
    "model_state_dict"
]

for key in required_objects:
    if key not in checkpoint:
        raise ValueError(
            f"Checkpoint is missing required object: {key}"
        )

encoder = checkpoint["encoder"]
preprocessor = checkpoint["preprocessor"]
kmeans = checkpoint["kmeans"]

numerical_features = checkpoint["numerical_features"]
categorical_features = checkpoint["categorical_features"]

categorical_cardinalities = checkpoint[
    "categorical_cardinalities"
]

n_clusters = checkpoint["n_clusters"]
latent_dim = checkpoint["latent_dim"]
hidden_dim = checkpoint["hidden_dim"]

feature_columns = (
    numerical_features + categorical_features
)

if list(train_df[feature_columns].columns) != feature_columns:
    raise ValueError("Training feature configuration mismatch.")

if list(reference_df[feature_columns].columns) != feature_columns:
    raise ValueError("Reference feature configuration mismatch.")

if checkpoint["condition_dim"] != n_clusters:
    raise ValueError("Checkpoint condition dimension mismatch.")

print("\nCheckpoint loaded successfully.")
print("Numerical features:", numerical_features)
print("Categorical features:", categorical_features)
print("Number of clusters:", n_clusters)


# ==================================================
# 4. INITIALIZE AND LOAD THE MODEL
# ==================================================

model = MixedTabularVAE(
    numerical_dim=len(numerical_features),
    categorical_cardinalities=categorical_cardinalities,
    condition_dim=n_clusters,
    latent_dim=latent_dim,
    hidden_dim=hidden_dim
).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("CVAE model loaded successfully.")


# ==================================================
# 5. VERIFY THE ALLOCATION AGAINST THIS CHECKPOINT
# ==================================================

# Use the saved preprocessing and K-Means.
# Do not fit them again.

X_train = preprocessor.transform(
    train_df[feature_columns]
)

X_reference = preprocessor.transform(
    reference_df[feature_columns]
)

train_labels = kmeans.predict(X_train)

reference_labels = kmeans.predict(X_reference)

print("\nTraining cluster distribution:")
print(
    pd.Series(train_labels)
    .value_counts()
    .sort_index()
)

print("\nReference cluster distribution:")
print(
    pd.Series(reference_labels)
    .value_counts()
    .sort_index()
)


# Recalculate the expected allocation.
expected_allocation = allocate_from_reference(
    train_labels=train_labels,
    reference_labels=reference_labels,
    n_clusters=n_clusters
)

expected_allocation = (
    expected_allocation
    .sort_values("cluster_id")
    .reset_index(drop=True)
)


# Load the previously saved allocation.
allocation_path = "data/evaluation/sample_allocation.csv"

if not os.path.exists(allocation_path):
    raise FileNotFoundError(
        "Allocation file not found. "
        "Run experiments.recalculate_mixed_allocation first."
    )

allocation_df = pd.read_csv(allocation_path)

required_columns = {
    "cluster_id",
    "additional_samples"
}

if not required_columns.issubset(allocation_df.columns):
    raise ValueError(
        f"Allocation file must contain {required_columns}"
    )

allocation_df["cluster_id"] = pd.to_numeric(
    allocation_df["cluster_id"],
    errors="raise"
).astype(int)

allocation_df["additional_samples"] = pd.to_numeric(
    allocation_df["additional_samples"],
    errors="raise"
)

if not np.isfinite(
    allocation_df["additional_samples"]
).all():
    raise ValueError("Sample allocations must be finite.")

if not np.equal(
    allocation_df["additional_samples"],
    np.floor(allocation_df["additional_samples"])
).all():
    raise ValueError("Sample allocations must be integers.")

allocation_df["additional_samples"] = (
    allocation_df["additional_samples"].astype(int)
)

if allocation_df["cluster_id"].duplicated().any():
    raise ValueError("Duplicate cluster IDs in allocation.")

if set(allocation_df["cluster_id"]) != set(range(n_clusters)):
    raise ValueError(
        "Allocation must contain exactly one row for every cluster."
    )

if (allocation_df["additional_samples"] < 0).any():
    raise ValueError("Negative sample allocation detected.")

allocation_df = (
    allocation_df
    .sort_values("cluster_id")
    .reset_index(drop=True)
)

# Critical consistency check:
# The allocation must belong to the exact saved K-Means model.

expected_counts = expected_allocation[
    "additional_samples"
].to_numpy()

provided_counts = allocation_df[
    "additional_samples"
].to_numpy()

if not np.array_equal(expected_counts, provided_counts):
    raise ValueError(
        "Saved allocation does not match the current checkpoint. "
        "Run experiments.recalculate_mixed_allocation again."
    )

print("\n========== VERIFIED SAMPLE ALLOCATION ==========")
print(allocation_df.to_string(index=False))

total_requested = int(
    allocation_df["additional_samples"].sum()
)

print("\nTotal candidates requested:", total_requested)


# ==================================================
# 6. CATEGORICAL SAMPLING FUNCTION
# ==================================================



def sample_valid_categories(categorical_outputs):

    sampled_categories = []

    for i, logits in enumerate(categorical_outputs):

        feature_name = categorical_features[i]

        # Categories are stored using feature names.
        valid_cardinality = len(
            encoder.categories[feature_name]
        )

        if valid_cardinality <= 0:
            raise ValueError(
                f"No valid categories for {feature_name}"
            )

        if logits.shape[1] != categorical_cardinalities[i]:
            raise ValueError(
                f"Output dimension mismatch for {feature_name}"
            )

        # Exclude the reserved unknown-category index.
        valid_logits = logits[:, :valid_cardinality]

        sampled = torch.distributions.Categorical(
            logits=valid_logits
        ).sample()

        sampled_categories.append(
            sampled.cpu().numpy()
        )

    if sampled_categories:
        return np.column_stack(
            sampled_categories
        ).astype(np.int64)

    return np.empty(
        (logits.shape[0] if categorical_outputs else 0, 0),
        dtype=np.int64
    )



# ==================================================
# 7. GENERATE SAMPLES IN BATCHES
# ==================================================

generated_frames = []

with torch.no_grad():

    for _, allocation_row in allocation_df.iterrows():

        cluster_id = int(allocation_row["cluster_id"])

        samples_needed = int(
            allocation_row["additional_samples"]
        )

        print(
            f"\nGenerating {samples_needed} samples "
            f"for cluster {cluster_id}..."
        )

        if samples_needed == 0:
            print("No generation required.")
            continue

        generated_for_cluster = []

        remaining = samples_needed

        while remaining > 0:

            current_batch_size = min(
                BATCH_SIZE,
                remaining
            )

            # Create cluster condition.
            condition = torch.zeros(
                (current_batch_size, n_clusters),
                dtype=torch.float32,
                device=device
            )

            condition[:, cluster_id] = 1.0

            # Sample latent vectors.
            z = model.sample_prior(condition)

            # Decode.
            numerical_output, categorical_outputs = model.decode(
                z,
                condition
            )

            X_num_generated = (
                numerical_output.cpu().numpy()
            )

            X_cat_generated = (
                sample_valid_categories(categorical_outputs)
            )

            # Decode back into original feature space.
            batch_df = encoder.inverse_transform(
                X_num_generated,
                X_cat_generated
            )

            batch_df["requested_cluster"] = cluster_id

            generated_for_cluster.append(batch_df)

            remaining -= current_batch_size

        cluster_generated_df = pd.concat(
            generated_for_cluster,
            ignore_index=True
        )

        generated_frames.append(cluster_generated_df)

        print(
            "Successfully generated:",
            len(cluster_generated_df)
        )


# ==================================================
# 8. COMBINE ALL GENERATED RECORDS
# ==================================================

if generated_frames:

    all_generated_df = pd.concat(
        generated_frames,
        ignore_index=True
    )

else:

    all_generated_df = pd.DataFrame(
        columns=feature_columns + ["requested_cluster"]
    )

if len(all_generated_df) != total_requested:
    raise RuntimeError(
        "Generated record count does not match allocation."
    )

print("\nTotal generated candidates:", len(all_generated_df))


# ==================================================
# 9. VALIDATE GENERATED CLUSTERS
# ==================================================

if len(all_generated_df) > 0:

    X_generated = preprocessor.transform(
        all_generated_df[feature_columns]
    )

    actual_labels = kmeans.predict(X_generated)

    all_generated_df["actual_cluster"] = actual_labels

    all_generated_df["cluster_match"] = (
        all_generated_df["requested_cluster"]
        == all_generated_df["actual_cluster"]
    )

    print("\n========== CLUSTER VALIDATION ==========")

    validation = pd.crosstab(
        all_generated_df["requested_cluster"],
        all_generated_df["actual_cluster"]
    )

    validation = validation.reindex(
        index=range(n_clusters),
        columns=range(n_clusters),
        fill_value=0
    )

    print("\nRequested vs actual cluster:")
    print(validation)

    matching_report = (
        all_generated_df
        .groupby("requested_cluster")["cluster_match"]
        .agg(["sum", "count", "mean"])
    )

    matching_report["matching_percentage"] = (
        matching_report["mean"] * 100
    )

    print("\nCluster-wise matching report:")
    print(matching_report)

    overall_match_rate = (
        all_generated_df["cluster_match"].mean() * 100
    )

    print(
        f"\nOverall cluster matching rate: "
        f"{overall_match_rate:.2f}%"
    )


# ==================================================
# 10. BASIC DATA VALIDATION
# ==================================================

print("\n========== BASIC VALIDATION ==========")

if len(all_generated_df) > 0:

    print("\nMissing values:")
    print(all_generated_df.isnull().sum())

    if all_generated_df.isnull().any().any():
        print("\nWARNING: Missing values detected.")

    else:
        print("\nNo missing values detected.")

    for column in numerical_features:

        generated_values = pd.to_numeric(
            all_generated_df[column],
            errors="coerce"
        )

        finite_values = np.isfinite(generated_values)

        print(f"\n{column}")

        print(
            "Original range:",
            train_df[column].min(),
            "to",
            train_df[column].max()
        )

        print(
            "Generated range:",
            generated_values.min(),
            "to",
            generated_values.max()
        )

        print(
            "All values finite:",
            finite_values.all()
        )

        if not finite_values.all():
            raise ValueError(
                f"Non-finite values generated for {column}"
            )

    for column in categorical_features:

        original_categories = set(
            train_df[column].dropna().astype(str)
        )

        generated_categories = set(
            all_generated_df[column].dropna().astype(str)
        )

        invalid_categories = (
            generated_categories - original_categories
        )

        print(f"\n{column}")

        print("Generated categories:", generated_categories)
        print("Invalid categories:", invalid_categories)

        if invalid_categories:
            raise ValueError(
                f"Invalid categories generated for {column}"
            )


# ==================================================
# 11. SAVE GENERATED DATA
# ==================================================

os.makedirs(
    "data/generated",
    exist_ok=True
)

output_path = (
    "data/generated/mixed_cvae_samples.csv"
)

all_generated_df.to_csv(
    output_path,
    index=False
)

print("\n========== GENERATION COMPLETE ==========")

print("Generated shape:", all_generated_df.shape)
print("Total candidates:", len(all_generated_df))
print("Saved to:", output_path)
