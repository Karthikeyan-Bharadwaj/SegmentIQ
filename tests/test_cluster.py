"""Cluster selection should recover the true k on well-separated blobs."""

import numpy as np
from sklearn.datasets import make_blobs

from segmentiq.segment.cluster import select_clusters


def test_kmeans_silhouette_recovers_true_k():
    X, _ = make_blobs(n_samples=600, centers=4, cluster_std=0.6, random_state=0)
    res = select_clusters(X, method="kmeans", k_min=2, k_max=8, random_state=0)
    assert res.best_k == 4
    assert res.criterion == "silhouette"


def test_gmm_bic_recovers_true_k():
    X, _ = make_blobs(n_samples=600, centers=3, cluster_std=0.7, random_state=1)
    res = select_clusters(X, method="gmm", k_min=2, k_max=8, random_state=1)
    assert res.best_k == 3
    assert res.criterion == "bic"


def test_labels_length_matches_input():
    X, _ = make_blobs(n_samples=120, centers=3, random_state=2)
    res = select_clusters(X, method="kmeans", k_min=2, k_max=5)
    assert len(res.labels) == 120
