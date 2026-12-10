
import pandas as pd

from src.data.inspector import inspect_dataset
from src.data.preprocessor import build_preprocessor


df = pd.DataFrame({
    "Age": [21, 25, 30, 35],
    "Income": [25000, 40000, 60000, 75000],
    "Department_Code": [101, 102, 101, 103],
    "City": ["Hyderabad", "Mumbai", "Delhi", "Chennai"],
    "Is_Eligible": [True, False, True, True],
    "Customer_ID": [1001, 1002, 1003, 1004]
})

config = {
    "categorical_features": ["Department_Code"],
    "excluded_features": ["Customer_ID"]
}

feature_types = inspect_dataset(df, config)

preprocessor = build_preprocessor(feature_types)

processed_data = preprocessor.fit_transform(df)

print("\n========== PREPROCESSING RESULTS ==========")
print("Original shape:", df.shape)
print("Processed shape:", processed_data.shape)

print("\nProcessed data:")
print(processed_data)

print("\nData type:", processed_data.dtype)
