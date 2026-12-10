
import pandas as pd
from sklearn.cluster import KMeans


def analyze_coverage(
    X,
    n_clusters=3,
    random_state=42
):
    """
    Discover regions in the processed feature space
    and calculate their record counts and proportions.
    """

    if hasattr(X, "to_numpy"):
        X = X.to_numpy()

    if X.ndim != 2:
        raise ValueError("Input data must be a 2D array.")

    if len(X) < n_clusters:
        raise ValueError("Number of clusters exceeds number of samples.")

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(X)

    cluster_counts = (
        pd.Series(cluster_labels)
        .value_counts()
        .sort_index()
    )

    report = pd.DataFrame({
        "record_count": cluster_counts,
        "percentage": cluster_counts / len(X) * 100
    })

    return cluster_labels, report, kmeans
