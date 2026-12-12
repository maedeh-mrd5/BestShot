"""Simple baselines the system must beat, expressed as orderings (best first)."""
from typing import Dict, List, Tuple

import numpy as np

from photoculling.schemas import ImageAnalysis, ImageRecord

Items = Dict[str, List[Tuple[ImageRecord, ImageAnalysis]]]


def baseline_orders(name: str, items: Items, group_ids, seed: int = 42) -> Dict[str, List[str]]:
    """name: 'random' | 'first' | 'laplacian'."""
    rng = np.random.default_rng(seed)
    orders = {}
    for g in group_ids:
        if g not in items:
            continue
        pairs = items[g]
        if name == "random":
            idx = rng.permutation(len(pairs))
            orders[g] = [pairs[i][0].name for i in idx]
        elif name == "first":      # the earliest shot of the burst
            key = lambda p: (p[0].timestamp if p[0].timestamp is not None else float("inf"), p[0].name)
            orders[g] = [r.name for r, _ in sorted(pairs, key=key)]
        elif name == "laplacian":  # only the sharpest image by Laplacian variance
            orders[g] = [r.name for r, a in sorted(pairs, key=lambda p: -p[1].sharp_global)]
        else:
            raise ValueError(f"Unknown baseline: {name}")
    return orders
