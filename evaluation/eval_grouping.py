import json
import random
from typing import Dict, List, Sequence

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix


def load_ground_truth(groups_json: str) -> Dict[str, str]:
    """Read groups.json ({group_id: [image names]}) and return {image name: group_id}."""
    with open(groups_json, "r", encoding="utf-8") as f:
        groups = json.load(f)
    name_to_group = {}
    for gid, names in groups.items():
        for name in names:
            if name in name_to_group:
                raise ValueError(f"Image '{name}' appears in more than one group.")
            name_to_group[name] = gid
    return name_to_group


def make_split(group_ids: Sequence[str], val_ratio: float, seed: int) -> Dict[str, List[str]]:
    """Split scenes (groups), not single images, into val/test so no scene leaks across splits."""
    ids = sorted(group_ids)
    random.Random(seed).shuffle(ids)
    n_val = max(1, int(round(len(ids) * val_ratio)))
    return {"val": sorted(ids[:n_val]), "test": sorted(ids[n_val:])}


def pairwise_prf(true_labels: Sequence, pred_labels: Sequence):
    """Pairwise precision / recall / F1.

    A 'pair' is two images placed in the same group.
    precision = correct predicted pairs / all predicted pairs
    recall    = correct predicted pairs / all true pairs
    """
    cm = contingency_matrix(true_labels, pred_labels, sparse=False).astype(np.float64)
    comb2 = lambda x: x * (x - 1) / 2.0
    tp = comb2(cm).sum()
    pred_pairs = comb2(cm.sum(axis=0)).sum()
    true_pairs = comb2(cm.sum(axis=1)).sum()
    # If there are no predicted (or true) pairs, the metric is defined as 0.0 here.
    precision = tp / pred_pairs if pred_pairs > 0 else 0.0
    recall = tp / true_pairs if true_pairs > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def evaluate_grouping(true_labels: Sequence, pred_labels: Sequence) -> Dict[str, float]:
    """Compute all grouping metrics at once."""
    p, r, f1 = pairwise_prf(true_labels, pred_labels)
    return {
        "pair_precision": float(p),
        "pair_recall": float(r),
        "pair_f1": float(f1),
        "ari": float(adjusted_rand_score(true_labels, pred_labels)),
        "nmi": float(normalized_mutual_info_score(true_labels, pred_labels)),
        "n_true_groups": int(len(set(true_labels))),
        "n_pred_groups": int(len(set(pred_labels))),
    }
