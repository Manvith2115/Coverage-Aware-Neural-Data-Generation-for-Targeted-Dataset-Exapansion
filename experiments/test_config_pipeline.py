
import pandas as pd

from src.data.config_loader import load_config
from src.data.inspector import inspect_dataset
from src.data.preprocessor import build_preprocessor


# Load configuration
config = load_config()

# Load dataset
df = pd.read_csv(config["dataset"]["file_path"])

# Read feature configuration
feature_config = config["dataset"]["features"]

# Detect feature types
feature_types = inspect_dataset(df, feature_config)

# Build and run preprocessing
preprocessor = build_preprocessor(feature_types)
processed_data = preprocessor.fit_transform(df)

print("\n========== CONFIG PIPELINE ==========")
print("Dataset:", config["dataset"]["file_path"])
print("Processed shape:", processed_data.shape)
print("Feature configuration:", feature_types)
