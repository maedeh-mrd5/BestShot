from typing import List, Optional

import numpy as np

from ..schemas import ImageRecord
from .clustering import cluster_features
from .time_window import split_into_time_windows


def group_images(records: List[ImageRecord], features: np.ndarray, use_time_window: bool,
                 time_gap_seconds: float, linkage: str, distance_threshold: float,
                 absorb_threshold: Optional[float] = None, absorb_max_size: int = 2) -> np.ndarray:
    """Return one global group label per image.

    Step 1 (optional): split images into time windows using EXIF timestamps.
    Step 2: cluster each window independently using visual features
            (agglomerative clustering, then the optional Absorb step for tiny clusters).
    """
    n = len(records)
    labels = np.full(n, -1, dtype=int)
    if n == 0:
        return labels

    if use_time_window:
        windows = split_into_time_windows([r.timestamp for r in records], time_gap_seconds)
    else:
        windows = [list(range(n))]

    next_label = 0
    for idx in windows:
        sub_labels = cluster_features(features[idx], distance_threshold, linkage,
                                      absorb_threshold, absorb_max_size)
        labels[idx] = sub_labels + next_label
        next_label += int(sub_labels.max()) + 1
    return labels
