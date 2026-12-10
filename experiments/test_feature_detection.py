
import pandas as pd

from src.data.inspector import inspect_dataset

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

print("\nFinal feature configuration:")
print(feature_types)
