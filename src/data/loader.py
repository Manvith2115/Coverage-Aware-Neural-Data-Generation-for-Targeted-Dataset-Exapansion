
from pathlib import Path
import pandas as pd


def load_csv(file_path):
    """
    Load a CSV file and return it as a Pandas DataFrame.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    if file_path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are supported.")

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError("The uploaded CSV file is empty.")

    if len(df.columns) == 0:
        raise ValueError("The CSV file has no columns.")

    return df
