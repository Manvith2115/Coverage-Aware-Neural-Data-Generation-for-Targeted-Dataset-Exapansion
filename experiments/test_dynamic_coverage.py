
import pandas as pd

from src.data.config_loader import load_config
from src.data.inspector import inspect_dataset
from src.data.preprocessor import build_preprocessor

from src.coverage.cluster_analyzer import analyze_coverage
from src.coverage.density_analyzer import analyze_density
from src.coverage.gap_detector import detect_coverage_gaps

# Load configuration and dataset
config = load_config()
df = pd.read_csv(config["dataset"]["file_path"])

# Detect features
feature_types = inspect_dataset(
    df,
    config["dataset"]["features"]
)

# Preprocess
preprocessor = build_preprocessor(feature_types)
X = preprocessor.fit_transform(df)

# Coverage analysis
labels, coverage_report, kmeans = analyze_coverage(
    X,
    n_clusters=config["coverage"]["n_clusters"]
)

# Density analysis
density, kde = analyze_density(X)

print("\n========== COVERAGE REPORT ==========")
print(coverage_report)

print("\n========== DENSITY REPORT ==========")
print("Mean density:", density.mean())
print("Minimum density:", density.min())
print("Maximum density:", density.max())

print("\n========== COMPLETE ==========")


gap_report = detect_coverage_gaps(
    coverage_report,
    density,
    labels
)

print("\n========== COVERAGE GAP REPORT ==========")
print(gap_report)