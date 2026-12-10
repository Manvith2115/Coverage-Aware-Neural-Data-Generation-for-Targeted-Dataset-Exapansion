
import pandas as pd
from pandas.api.types import is_numeric_dtype


def detect_feature_types(
    df,
    numerical_features=None,
    categorical_features=None,
    excluded_features=None
):
    numerical_features = numerical_features or []
    categorical_features = categorical_features or []
    excluded_features = excluded_features or []

    # Validate column names
    all_columns = set(df.columns)

    for feature in numerical_features + categorical_features + excluded_features:
        if feature not in all_columns:
            raise ValueError(f"Column not found: {feature}")

    # Validate conflicting configurations
    numerical_set = set(numerical_features)
    categorical_set = set(categorical_features)
    excluded_set = set(excluded_features)

    if numerical_set & categorical_set:
        raise ValueError("A feature cannot be both numerical and categorical.")

    if (numerical_set | categorical_set) & excluded_set:
        raise ValueError("An excluded feature cannot also be a model feature.")

    numerical = []
    categorical = []

    for column in df.columns:

        if column in excluded_set:
            continue

        # Manual override takes priority
        if column in numerical_set:
            numerical.append(column)

        elif column in categorical_set:
            categorical.append(column)

        # Automatic detection
        elif is_numeric_dtype(df[column]) and not pd.api.types.is_bool_dtype(df[column]):
            numerical.append(column)

        else:
            categorical.append(column)

    return {
        "numerical_features": numerical,
        "categorical_features": categorical,
        "excluded_features": list(excluded_set)
    }


def inspect_dataset(df, feature_config=None):

    feature_config = feature_config or {}

    feature_types = detect_feature_types(
        df,
        numerical_features=feature_config.get("numerical_features"),
        categorical_features=feature_config.get("categorical_features"),
        excluded_features=feature_config.get("excluded_features")
    )

    print("\n========== DATASET INFORMATION ==========")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    print("\nNumerical features:")
    print(feature_types["numerical_features"])

    print("\nCategorical features:")
    print(feature_types["categorical_features"])

    print("\nExcluded features:")
    print(feature_types["excluded_features"])

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    return feature_types
