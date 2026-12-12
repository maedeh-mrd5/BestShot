from typing import Dict, List, Optional

from ..schemas import ScoreBreakdown
from .normalize import absolute, minmax, ratio_to_max

# How each criterion is brought to [0, 1] inside a group.
NORMALIZATION = {
    "sharpness": "ratio_to_max",
    "face_sharpness": "ratio_to_max",
    "aesthetic": "minmax",
    "exposure": "absolute",
    "eyes": "absolute",
    "expression": "absolute",
}
CRITERIA = list(NORMALIZATION.keys())
NEUTRAL = 0.5   # value used for an image that lacks a criterion others have (e.g. face not detected)


def normalize_group(raw: Dict[str, List[Optional[float]]], min_coverage: float = 0.5,
                    min_spread: float = 0.02) -> Dict[str, List[float]]:
    """Normalize every ACTIVE criterion of a group to [0, 1].

    A criterion is inactive (dropped for this group) when too few images have a value,
    or when it is relative (needs a comparison) and fewer than 2 images have a value.
    Images that miss an active criterion get the neutral value 0.5.
    """
    n = len(next(iter(raw.values()))) if raw else 0
    out: Dict[str, List[float]] = {}
    for crit, vals in raw.items():
        avail = [v for v in vals if v is not None]
        if not avail or len(avail) / n < min_coverage:
            continue
        mode = NORMALIZATION.get(crit, "absolute")
        if mode != "absolute" and len(avail) < 2:
            continue
        if mode == "ratio_to_max":
            normed = ratio_to_max(vals)
        elif mode == "minmax":
            normed = minmax(vals, min_spread)
        else:
            normed = absolute(vals)
        out[crit] = [NEUTRAL if v is None else v for v in normed]
    return out


def rank_group(raw: Dict[str, List[Optional[float]]], weights: Dict[str, float],
               min_coverage: float = 0.5, min_spread: float = 0.02,
               eyes_closed_threshold: float = 0.30, eyes_closed_penalty: float = 1.0) -> List[ScoreBreakdown]:
    """Score every image of a group with a weighted sum of the normalized criteria.

    total = sum(w_c * s_c) / sum(w_c) over the criteria that are active in this group,
    so a group without faces is ranked by the remaining criteria only.
    Hard rule: an image with closed eyes (eyes score below the threshold) gets a large
    penalty, unless EVERY image of the group has closed eyes.
    """
    n = len(next(iter(raw.values()))) if raw else 0
    if n == 0:
        return []
    norm = normalize_group(raw, min_coverage, min_spread)
    active = [c for c in norm if weights.get(c, 0.0) > 0]
    wsum = sum(weights[c] for c in active)

    totals = []
    for i in range(n):
        totals.append(sum(weights[c] * norm[c][i] for c in active) / wsum if wsum > 0 else 0.0)

    flags = [[] for _ in range(n)]
    eyes = raw.get("eyes")
    if eyes is not None:
        closed = [v is not None and v < eyes_closed_threshold for v in eyes]
        has_value = [v is not None for v in eyes]
        all_closed = all(c for c, h in zip(closed, has_value) if h) and any(has_value)
        for i in range(n):
            if closed[i]:
                flags[i].append("eyes_closed")
                if not all_closed:
                    totals[i] -= eyes_closed_penalty

    order = sorted(range(n), key=lambda i: (-totals[i], i))
    rank_of = {i: r + 1 for r, i in enumerate(order)}
    return [
        ScoreBreakdown(
            raw={c: raw[c][i] for c in raw},
            scores={c: (norm[c][i] if c in norm else None) for c in raw},
            total=float(totals[i]),
            rank=rank_of[i],
            flags=flags[i],
        )
        for i in range(n)
    ]
