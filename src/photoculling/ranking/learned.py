from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression

from .weighted import CRITERIA, normalize_group


def normalized_matrix(raw: Dict[str, list], criteria: Sequence[str] = CRITERIA,
                      min_coverage: float = 0.5, min_spread: float = 0.02) -> np.ndarray:
    """(n_images, n_criteria) matrix of normalized scores; inactive criteria become 0 (no effect)."""
    norm = normalize_group(raw, min_coverage, min_spread)
    n = len(next(iter(raw.values())))
    return np.array([[norm[c][i] if c in norm else 0.0 for c in criteria] for i in range(n)], dtype=np.float64)


def fit_pairwise_weights(groups: List[Tuple[np.ndarray, int]], criteria: Sequence[str] = CRITERIA,
                         C: float = 1.0) -> Dict[str, float]:
    """Learn criterion weights from human choices with pairwise logistic regression.

    groups: list of (matrix, best_index). For every group, the human-chosen image is compared with
    each other image: the feature is the difference of their normalized scores, the label is
    'chosen image wins'. Both orders of each pair are used so the model has no bias term.
    Negative coefficients are clipped to 0 (a better criterion value should never hurt) and the
    weights are scaled to sum to 1.
    """
    X, y = [], []
    for mat, best in groups:
        for j in range(len(mat)):
            if j == best:
                continue
            d = mat[best] - mat[j]
            X.extend([d, -d])
            y.extend([1, 0])
    if not X or len(set(y)) < 2:
        raise ValueError("Not enough annotated groups to fit weights.")
    clf = LogisticRegression(fit_intercept=False, C=C, max_iter=1000)
    clf.fit(np.array(X), np.array(y))
    w = np.clip(clf.coef_[0], 0.0, None)
    if w.sum() <= 0:
        raise ValueError("All learned weights are zero; the data may be too small or inconsistent.")
    w = w / w.sum()
    return {c: float(v) for c, v in zip(criteria, w)}
