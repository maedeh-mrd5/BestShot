from typing import List, Optional

Values = List[Optional[float]]


def ratio_to_max(vals: Values) -> Values:
    """Divide by the best value of the group: 1.0 = as good as the best, 0.5 = half as good."""
    avail = [v for v in vals if v is not None]
    m = max(avail) if avail else 0.0
    if m <= 0:
        return [None if v is None else 1.0 for v in vals]
    return [None if v is None else float(v / m) for v in vals]


def minmax(vals: Values, min_spread: float = 0.0) -> Values:
    """Rescale the group's values to [0, 1]. If all values are (almost) equal, return 1.0."""
    avail = [v for v in vals if v is not None]
    lo, hi = (min(avail), max(avail)) if avail else (0.0, 0.0)
    if hi - lo <= max(min_spread, 1e-12):
        return [None if v is None else 1.0 for v in vals]
    return [None if v is None else float((v - lo) / (hi - lo)) for v in vals]


def absolute(vals: Values) -> Values:
    """Values are already in [0, 1] and meaningful on their own (e.g. eye openness)."""
    return [None if v is None else float(min(max(v, 0.0), 1.0)) for v in vals]
