"""How much do the human annotators agree with each other? (the ceiling for any system)."""
from itertools import combinations
from typing import Dict, Optional

import pandas as pd


def annotator_agreement(annotations: pd.DataFrame, group_sizes: Dict[str, int]) -> Optional[Dict[str, float]]:
    """Pairwise agreement on the chosen best image, plus a chance-corrected kappa.

    observed agreement: share of groups where two annotators picked the same image
    chance agreement  : mean of 1 / (number of images in the group)
    kappa = (observed - chance) / (1 - chance)
    Returns None when fewer than two annotators share any group.
    """
    by = {a: dict(zip(d["group_id"], d["best_image"])) for a, d in annotations.groupby("annotator")}
    obs, chance = [], []
    for a, b in combinations(sorted(by), 2):
        for g in set(by[a]) & set(by[b]):
            n = group_sizes.get(g, 0)
            if n < 2:
                continue
            obs.append(float(by[a][g] == by[b][g]))
            chance.append(1.0 / n)
    if not obs:
        return None
    po, pe = sum(obs) / len(obs), sum(chance) / len(chance)
    return {"n_comparisons": len(obs), "observed_agreement": po, "chance_agreement": pe,
            "kappa": (po - pe) / (1 - pe) if pe < 1 else 0.0}
