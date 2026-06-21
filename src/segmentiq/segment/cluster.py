"""Cluster selection: KMeans (silhouette) or GMM (BIC) over a range of k."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture


@dataclass
class ClusterResult:
    method: str
    best_k: int
    labels: np.ndarray
    scores: dict[int, float] = field(default_factory=dict)
    criterion: str = "silhouette"


def select_clusters(
    X: np.ndarray,
    method: str = "kmeans",
    k_min: int = 2,
    k_max: int = 8,
    random_state: int = 42,
) -> ClusterResult:
    """Pick k by silhouette (KMeans, higher=better) or BIC (GMM, lower=better)."""
    k_max = min(k_max, max(k_min, len(X) - 1))
    scores: dict[int, float] = {}
    fitted: dict[int, np.ndarray] = {}

    for k in range(k_min, k_max + 1):
        if method == "gmm":
            model = GaussianMixture(n_components=k, random_state=random_state, n_init=2)
            labels = model.fit_predict(X)
            scores[k] = float(model.bic(X))  # lower is better
        else:
            model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
            labels = model.fit_predict(X)
            scores[k] = float(silhouette_score(X, labels)) if len(set(labels)) > 1 else -1.0
        fitted[k] = labels

    if method == "gmm":
        best_k = min(scores, key=scores.get)
        criterion = "bic"
    else:
        best_k = max(scores, key=scores.get)
        criterion = "silhouette"

    return ClusterResult(
        method=method, best_k=best_k, labels=fitted[best_k], scores=scores, criterion=criterion
    )
