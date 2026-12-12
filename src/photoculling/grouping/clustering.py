from typing import Optional

import numpy as np
from sklearn.cluster import AgglomerativeClustering


def absorb_small_clusters(features: np.ndarray, labels: np.ndarray, absorb_threshold: float,
                          max_small_size: int = 2, linkage: str = "average") -> np.ndarray:
    """The "+Absorb" step: merge very small clusters into a close, larger cluster.

    A cluster with at most `max_small_size` images is "small"; a cluster with more images is
    "large". Every small cluster is compared with every large cluster using the same cosine
    distance and linkage as the clustering itself (average linkage = mean pairwise distance).
    If the nearest large cluster is closer than or equal to `absorb_threshold`, the small cluster
    is merged into it; otherwise it stays as it is. Distances are always measured against the
    clusters as they were before this step, so the result does not depend on the processing order.
    Small clusters are never merged with each other.

    Returns consecutive labels 0..K-1.
    """
    labels = np.asarray(labels).copy()
    ids, counts = np.unique(labels, return_counts=True)
    small = ids[counts <= max_small_size]
    large = ids[counts > max_small_size]

    if len(small) and len(large):
        feats = np.asarray(features, dtype=np.float64)
        feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)
        dist = 1.0 - feats @ feats.T                      # pairwise cosine distance
        reduce = {"average": np.mean, "complete": np.max, "single": np.min}[linkage]
        original = labels.copy()
        large_members = {int(c): np.where(original == c)[0] for c in large}
        for s in small:
            s_idx = np.where(original == s)[0]
            best_label, best_dist = None, np.inf
            for c, c_idx in large_members.items():
                d = float(reduce(dist[np.ix_(s_idx, c_idx)]))
                if d < best_dist:
                    best_label, best_dist = c, d
            if best_label is not None and best_dist <= absorb_threshold:
                labels[s_idx] = best_label

    return np.unique(labels, return_inverse=True)[1].astype(int)


def cluster_features(features: np.ndarray, distance_threshold: float, linkage: str = "average",
                     absorb_threshold: Optional[float] = None, absorb_max_size: int = 2) -> np.ndarray:
    """Cluster L2-normalized features with agglomerative clustering (+ optional Absorb step).

    The number of clusters is not fixed: two clusters are merged only while their
    cosine distance is below `distance_threshold`. If `absorb_threshold` is given, clusters of at
    most `absorb_max_size` images are afterwards merged into a close larger cluster
    (see absorb_small_clusters).
    """
    n = len(features)
    if n == 0:
        return np.array([], dtype=int)
    if n == 1:
        return np.array([0], dtype=int)
    model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="cosine",
        linkage=linkage,
    )
    labels = model.fit_predict(features)
    if absorb_threshold is not None:
        labels = absorb_small_clusters(features, labels, absorb_threshold, absorb_max_size, linkage)
    return labels
