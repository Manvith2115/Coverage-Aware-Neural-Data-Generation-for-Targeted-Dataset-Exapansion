
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def calculate_priority_score(values):
    """
    Lower values receive higher priority.
    If all values are equal, assign a neutral score.
    """

    values = pd.Series(values)

    if values.nunique() == 1:
        return pd.Series(0.5, index=values.index)

    scaler = MinMaxScaler()

    scores = scaler.fit_transform(
        -values.to_numpy().reshape(-1, 1)
    ).flatten()

    return pd.Series(scores, index=values.index)


def detect_coverage_gaps(coverage_report, density, cluster_labels):

    density_df = pd.DataFrame({
        "cluster_id": cluster_labels,
        "density": density
    })

    cluster_density = density_df.groupby(
        "cluster_id"
    )["density"].mean()

    report = coverage_report.copy()
    report.index.name = "cluster_id"

    report["mean_density"] = cluster_density

    report["population_score"] = calculate_priority_score(
        report["percentage"]
    )

    report["density_score"] = calculate_priority_score(
        report["mean_density"]
    )

    report["priority_score"] = (
        0.5 * report["population_score"] +
        0.5 * report["density_score"]
    )

    return report.sort_values(
        "priority_score",
        ascending=False
    )
