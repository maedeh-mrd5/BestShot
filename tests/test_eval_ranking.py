import pandas as pd

from evaluation.agreement import annotator_agreement
from evaluation.baselines import baseline_orders
from evaluation.eval_ranking import load_annotations, ranking_metrics
from photoculling.schemas import ImageAnalysis, ImageRecord


def _ann(rows):
    return pd.DataFrame(rows, columns=["annotator", "group_id", "best_image"])


def test_ranking_metrics_basic():
    orders = {"g1": ["a", "b", "c", "d"], "g2": ["x", "y"]}
    ann = _ann([("p", "g1", "a"), ("p", "g2", "y")])         # ranks 1 and 2
    m = ranking_metrics(orders, ann)
    assert m["n_trials"] == 2
    assert m["hit@1"] == 0.5 and m["hit@2"] == 1.0
    assert abs(m["mrr"] - 0.75) < 1e-9
    assert abs(m["pairwise_acc"] - (1.0 + 0.0) / 2) < 1e-9   # g1: 3/3 below, g2: 0/1 below
    assert abs(m["chance_hit@1"] - (0.25 + 0.5) / 2) < 1e-9


def test_ranking_metrics_skips_unknown_groups():
    assert ranking_metrics({"g1": ["a", "b"]}, _ann([("p", "zzz", "a")])) == {"n_trials": 0}


def test_annotator_agreement():
    ann = _ann([("p", "g1", "a"), ("q", "g1", "a"), ("p", "g2", "x"), ("q", "g2", "y")])
    r = annotator_agreement(ann, {"g1": 4, "g2": 2})
    assert r["n_comparisons"] == 2 and r["observed_agreement"] == 0.5
    assert abs(r["chance_agreement"] - (0.25 + 0.5) / 2) < 1e-9
    assert annotator_agreement(_ann([("p", "g1", "a")]), {"g1": 4}) is None


def test_load_annotations_merges_files_and_keeps_latest(tmp_path):
    _ann([("p", "g1", "a")]).to_csv(tmp_path / "annotations_p.csv", index=False)
    _ann([("q", "g1", "b"), ("q", "g1", "c")]).to_csv(tmp_path / "annotations_q.csv", index=False)
    df = load_annotations(str(tmp_path / "annotations*.csv"))
    assert len(df) == 2
    assert df[df.annotator == "q"].iloc[0]["best_image"] == "c"


def test_baselines():
    mk = lambda n, t, s: (ImageRecord(n, n, t), ImageAnalysis(sharp_global=s, sharp_face=None, exposure={}))
    items = {"g": [mk("b", 20.0, 5.0), mk("a", 10.0, 1.0), mk("c", 30.0, 9.0)]}
    assert baseline_orders("first", items, ["g"])["g"] == ["a", "b", "c"]
    assert baseline_orders("laplacian", items, ["g"])["g"] == ["c", "b", "a"]
    assert sorted(baseline_orders("random", items, ["g"], seed=1)["g"]) == ["a", "b", "c"]
