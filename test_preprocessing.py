
from src.data.loader import load_csv
from src.data.inspector import detect_feature_types
from src.data.preprocessor import build_preprocessor


def main():

    # Load the dataset
    df = load_csv("data/raw/demo.csv")

    # Detect feature types
    numerical, categorical = detect_feature_types(df)

    # Build the preprocessing pipeline
    preprocessor = build_preprocessor(
        numerical,
        categorical
    )

    # Fit and transform the sample dataset
    processed_data = preprocessor.fit_transform(df)

    print("Original shape:", df.shape)
    print("Processed shape:", processed_data.shape)

    print("\nProcessed data:")
    print(processed_data)

    print("\nProcessed data type:", processed_data.dtype)


if __name__ == "__main__":
    main()
