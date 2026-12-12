import numpy as np

from photoculling.ranking.learned import fit_pairwise_weights, normalized_matrix
from photoculling.ranking.normalize import minmax, ratio_to_max
from photoculling.ranking.weighted import CRITERIA, normalize_group, rank_group

W = {"sharpness": 0.3, "face_sharpness": 0.2, "exposure": 0.2, "eyes": 0.3, "expression": 0.0, "aesthetic": 0.0}


def _raw(sharp, expo, eyes=None, face_sharp=None):
    n = len(sharp)
    return {"sharpness": sharp, "face_sharpness": face_sharp or [None] * n, "exposure": expo,
            "eyes": eyes or [None] * n, "expression": [None] * n, "aesthetic": [None] * n}


def test_ratio_to_max_and_minmax():
    assert ratio_to_max([10, 5, None]) == [1.0, 0.5, None]
    assert minmax([1, 2, 3]) == [0.0, 0.5, 1.0]
    assert minmax([1.0, 1.0, 1.0]) == [1.0, 1.0, 1.0]       # no spread -> no penalty for anyone


def test_inactive_criteria_are_dropped():
    norm = normalize_group(_raw([10, 8, 6], [0.9, 0.8, 0.7]))
    assert set(norm) == {"sharpness", "exposure"}              # no faces -> eyes/face_sharpness inactive


def test_best_image_is_sharp_and_well_exposed():
    res = rank_group(_raw([30, 10, 28], [0.9, 0.9, 0.3]), W)
    ranks = [r.rank for r in res]
    assert ranks[0] == 1 and ranks[1] != 1
    assert res[0].total > res[2].total > res[1].total or res[0].total > res[1].total


def test_closed_eyes_penalty_but_not_when_all_closed():
    # image 0 is the sharpest but has closed eyes
    raw = _raw([30, 25, 20], [0.8, 0.8, 0.8], eyes=[0.0, 1.0, 1.0])
    res = rank_group(raw, W)
    assert "eyes_closed" in res[0].flags and res[0].rank == 3
    all_closed = rank_group(_raw([30, 25, 20], [0.8, 0.8, 0.8], eyes=[0.0, 0.0, 0.0]), W)
    assert all_closed[0].rank == 1                             # nobody is penalized
    assert all("eyes_closed" in r.flags for r in all_closed)


def test_missing_value_gets_neutral_score():
    raw = _raw([30, 20, 10], [0.8, 0.8, 0.8], eyes=[1.0, None, 1.0])
    res = rank_group(raw, W)
    assert res[1].scores["eyes"] == 0.5


def test_all_zero_weights_do_not_crash():
    res = rank_group(_raw([3, 2], [0.5, 0.6]), {c: 0.0 for c in CRITERIA})
    assert len(res) == 2 and {r.rank for r in res} == {1, 2}


def test_learned_weights_find_the_deciding_criterion():
    rng = np.random.default_rng(0)
    train = []
    for _ in range(40):
        sharp = rng.uniform(5, 50, 4).tolist()          # humans always choose the sharpest
        expo = rng.uniform(0.3, 1.0, 4).tolist()        # exposure is random noise
        raw = _raw(sharp, expo)
        train.append((normalized_matrix(raw), int(np.argmax(sharp))))
    w = fit_pairwise_weights(train)
    assert abs(sum(w.values()) - 1) < 1e-9
    assert w["sharpness"] > 0.7 and w["sharpness"] > w["exposure"]
