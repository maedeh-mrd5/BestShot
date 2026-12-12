"""Metrics for 'does the system pick the same best image as people do?'.

Evaluation is done on the GROUND-TRUTH groups (not on predicted clusters) so the
ranking quality is measured separately from the clustering quality.
"""
import glob
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from photoculling.io.loader import build_records
from photoculling.pipeline import compute_analyses, rank_raw, raw_scores
from photoculling.quality import build_scorers
from photoculling.schemas import ImageAnalysis, ImageRecord

from .eval_grouping import load_ground_truth


def load_annotations(pattern: str) -> pd.DataFrame:
    """Load one or more annotation CSVs (glob pattern). Columns: annotator, group_id, best_image."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No annotation files match: {pattern}")
    df = pd.concat([pd.read_csv(f, dtype=str) for f in files], ignore_index=True)
    missing = {"annotator", "group_id", "best_image"} - set(df.columns)
    if missing:
        raise ValueError(f"Annotation files are missing columns: {missing}")
    # If someone re-annotated a group, keep the latest answer.
    df = df.drop_duplicates(subset=["annotator", "group_id"], keep="last").reset_index(drop=True)
    print(f"[annotations] {len(df)} answers from {df['annotator'].nunique()} annotator(s) "
          f"in {len(files)} file(s)")
    return df


def prepare_groups(images_dir: str, groups_json: str, cfg: dict, cache_dir: str, min_size: int = 2):
    """Measure all annotated images and organize them per ground-truth group.

    Returns (items_by_group, names_by_group, raw_by_group):
      items_by_group[gid] = [(ImageRecord, ImageAnalysis), ...]
      names_by_group[gid] = [image names]
      raw_by_group[gid]   = {criterion: [raw value per image]}
    """
    gt = load_ground_truth(groups_json)
    records = [r for r in build_records(images_dir) if r.name in gt]
    print(f"[eval] {len(records)} annotated images found in {images_dir}")
    analyses = compute_analyses(records, cfg, cache_dir)

    items: Dict[str, List[Tuple[ImageRecord, ImageAnalysis]]] = {}
    for r, a in zip(records, analyses):
        items.setdefault(gt[r.name], []).append((r, a))
    items = {g: v for g, v in items.items() if len(v) >= min_size}

    scorers = build_scorers(cfg["quality"])
    names = {g: [r.name for r, _ in v] for g, v in items.items()}
    raw = {g: raw_scores([a for _, a in v], scorers) for g, v in items.items()}
    return items, names, raw


def orders_from_raw(names_by_group: Dict[str, List[str]], raw_by_group: Dict[str, dict],
                    rcfg: dict, weights: Optional[Dict[str, float]] = None,
                    group_ids: Optional[Sequence[str]] = None) -> Dict[str, List[str]]:
    """System ranking (best first) for each group."""
    orders = {}
    for g in (group_ids if group_ids is not None else names_by_group):
        if g not in raw_by_group:
            continue
        bds = rank_raw(raw_by_group[g], rcfg, weights)
        idx = sorted(range(len(bds)), key=lambda i: bds[i].rank)
        orders[g] = [names_by_group[g][i] for i in idx]
    return orders


def ranking_metrics(orders: Dict[str, List[str]], annotations: pd.DataFrame,
                    ks: Sequence[int] = (1, 2, 3)) -> Dict[str, float]:
    """Compare a system ordering with the humans' 'best image' choices.

    Every (annotator, group) answer is one trial:
      hit@k         : the human's choice is among the system's top-k
      mrr           : mean of 1 / (system rank of the human's choice)
      pairwise_acc  : share of the other images that the system ranks BELOW the human's choice
      chance_hit@k  : expected hit@k of a random ordering (the lower bound to beat)
    """
    ranks, sizes = [], []
    for _, a in annotations.iterrows():
        order = orders.get(a["group_id"])
        if not order or a["best_image"] not in order or len(order) < 2:
            continue
        ranks.append(order.index(a["best_image"]) + 1)
        sizes.append(len(order))
    if not ranks:
        return {"n_trials": 0}
    ranks, sizes = np.array(ranks), np.array(sizes)
    out = {"n_trials": int(len(ranks))}
    for k in ks:
        out[f"hit@{k}"] = float((ranks <= k).mean())
    out["mrr"] = float((1.0 / ranks).mean())
    out["pairwise_acc"] = float(((sizes - ranks) / (sizes - 1)).mean())
    for k in ks:
        out[f"chance_hit@{k}"] = float((np.minimum(k, sizes) / sizes).mean())
    return out
