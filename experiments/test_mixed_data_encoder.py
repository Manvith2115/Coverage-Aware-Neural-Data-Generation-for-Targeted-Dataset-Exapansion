
import pandas as pd

from src.data.config_loader import load_config
from src.data.inspector import inspect_dataset
from src.data.mixed_data_encoder import MixedTabularEncoder


# Load configuration and dataset
config = load_config()

df = pd.read_csv(
    config["dataset"]["file_path"]
)

# Detect feature types
feature_types = inspect_dataset(
    df,
    config["dataset"]["features"]
)

# Create and fit encoder
encoder = MixedTabularEncoder(feature_types)

encoded = encoder.fit_transform(df)

X_num = encoded["X_num"]
X_cat = encoded["X_cat"]

print("\n========== MIXED DATA ENCODING ==========")

print("Numerical shape:", X_num.shape)
print("Categorical shape:", X_cat.shape)

print("\nNumerical data:")
print(X_num)

print("\nCategorical integer codes:")
print(X_cat)

print("\nCategorical cardinalities:")
print(encoder.categorical_cardinalities)

# Decode to original representation
decoded_df = encoder.inverse_transform(
    X_num,
    X_cat
)

print("\n========== DECODED DATA ==========")
print(decoded_df)

# Check categorical round-trip
for column in feature_types["categorical_features"]:
    original = df[column].fillna(
        encoder.missing_tokens[column]
    ).astype(str).tolist()

    decoded = decoded_df[column].tolist()

    assert original == decoded, (
        f"Categorical round-trip failed for {column}"
    )

print("\nCategorical round-trip successful!")
