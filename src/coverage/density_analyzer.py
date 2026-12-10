
import numpy as np
from sklearn.neighbors import KernelDensity


def analyze_density(
    X,
    bandwidth=0.5
):
    """
    Estimate density around each record
    using Kernel Density Estimation.
    """

    if hasattr(X, "to_numpy"):
        X = X.to_numpy()

    if X.ndim != 2:
        raise ValueError("Input data must be a 2D array.")

    kde = KernelDensity(
        kernel="gaussian",
        bandwidth=bandwidth
    )

    kde.fit(X)

    log_density = kde.score_samples(X)
    density = np.exp(log_density)

    return density, kde
