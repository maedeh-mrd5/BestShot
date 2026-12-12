"""End-to-end smoke test without torch or mediapipe (pHash features, faces disabled)."""
import copy
import subprocess
import sys
from pathlib import Path

from evaluation.eval_grouping import evaluate_grouping, load_ground_truth
from evaluation.eval_ranking import load_annotations, orders_from_raw, prepare_groups, ranking_metrics
from photoculling.pipeline import run_pipeline
from photoculling.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


def _cfg():
    cfg = load_config(str(ROOT / "configs" / "default.yaml"))
    cfg["features"]["extractor"] = "phash"
    cfg["quality"]["faces"]["enabled"] = False
    return cfg


def test_full_pipeline_on_synthetic_data(tmp_path):
    data = tmp_path / "fake"
    subprocess.run([sys.executable, str(ROOT / "tools" / "make_fake_data.py"), "--out", str(data), "--scenes", "8"],
                   check=True, capture_output=True)
    cfg = _cfg()
    cache = str(tmp_path / "cache")

    # 1) grouping with pHash: scenes are very different from each other
    records, labels, groups = run_pipeline(str(data / "images"), cfg, cache,
                                           grouping_params={"use_time_window": False, "distance_threshold": 0.3})
    gt = load_ground_truth(str(data / "groups.json"))
    m = evaluate_grouping([gt[r.name] for r in records], labels.tolist())
    assert m["pair_f1"] > 0.8, m

    # 2) ranking on ground-truth groups vs the synthetic 'human' choices (sharp + well exposed)
    items, names, raw = prepare_groups(str(data / "images"), str(data / "groups.json"), cfg, cache)
    ann = load_annotations(str(data / "annotations_fake.csv"))
    orders = orders_from_raw(names, raw, cfg["ranking"])
    r = ranking_metrics(orders, ann)
    assert r["hit@1"] >= 0.9, r
    assert r["hit@1"] > r["chance_hit@1"] + 0.4
