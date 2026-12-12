"""Ablation: how much does each criterion contribute to matching human choices?"""
from typing import Dict, List, Sequence

import pandas as pd

from .eval_ranking import orders_from_raw, ranking_metrics


def run_ablation(names_by_group: Dict[str, List[str]], raw_by_group: dict, weights: Dict[str, float],
                 rcfg: dict, annotations: pd.DataFrame, group_ids: Sequence[str]) -> pd.DataFrame:
    """Evaluate: all criteria, each criterion removed, and each criterion alone."""
    used = [c for c, w in weights.items() if w > 0]
    settings = [("all criteria", weights)]
    settings += [(f"without {c}", {**weights, c: 0.0}) for c in used]
    settings += [(f"only {c}", {k: (v if k == c else 0.0) for k, v in weights.items()}) for c in used]

    rows = []
    for label, w in settings:
        orders = orders_from_raw(names_by_group, raw_by_group, rcfg, w, group_ids)
        m = ranking_metrics(orders, annotations)
        rows.append({"setting": label, **{k: m.get(k) for k in ("n_trials", "hit@1", "hit@2", "mrr", "pairwise_acc")}})
    return pd.DataFrame(rows)
