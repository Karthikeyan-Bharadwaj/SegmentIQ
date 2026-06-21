"""2D projection for visualisation: UMAP if available, else PCA fallback."""

from __future__ import annotations

import numpy as np

try:  # pragma: no cover - depends on optional install
    import umap  # noqa: F401

    _HAS_UMAP = True
except Exception:  # pragma: no cover
    _HAS_UMAP = False

from sklearn.decomposition import PCA


def project_2d(X: np.ndarray, method: str = "umap", seed: int = 42) -> tuple[np.ndarray, str]:
    """Return (coords Nx2, method_used). Falls back to PCA if UMAP is missing."""
    if method == "umap" and _HAS_UMAP and len(X) > 10:
        import umap

        reducer = umap.UMAP(n_components=2, random_state=seed, n_neighbors=min(15, len(X) - 1))
        return reducer.fit_transform(X), "umap"
    coords = PCA(n_components=2, random_state=seed).fit_transform(X)
    return coords, "pca"


def umap_available() -> bool:
    return _HAS_UMAP
