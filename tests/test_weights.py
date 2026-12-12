"""Weights of the final-photo score: equal by default, user-adjustable, and the web page's JS gives the same scores."""
import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from quality_adapter import (CRITERIA, DEFAULT_WEIGHTS, combine_group, combine_scores, normalize_weights,
                             scoring_info)

ROOT = Path(__file__).resolve().parent.parent


def m(sharp=0.5, expo=0.5, face=1.0, eyes=0.9, expr=0.5):
    return {"sharpness": sharp, "exposure": expo, "face": face, "eyes": eyes, "expression": expr}


def test_default_weights_are_equal_and_sum_to_one():
    assert set(DEFAULT_WEIGHTS) == set(CRITERIA)
    assert all(abs(v - 0.2) < 1e-12 for v in DEFAULT_WEIGHTS.values())
    assert abs(sum(DEFAULT_WEIGHTS.values()) - 1.0) < 1e-12


def test_no_weights_means_equal_weights():
    group = [m(sharp=0.9, expr=0.1), m(sharp=0.2, expr=0.9)]
    assert combine_group(group) == combine_group(group, DEFAULT_WEIGHTS)
    # equal weights = plain average of the five criteria
    assert combine_group(group)[0] == round((0.9 + 0.5 + 1.0 + 0.9 + 0.1) / 5, 4)


def test_normalize_weights_accepts_any_scale_and_repairs_bad_input():
    w = normalize_weights({"sharpness": 3, "exposure": 1, "face": 0, "eyes": 0, "expression": 0})
    assert abs(w["sharpness"] - 0.75) < 1e-12 and abs(w["exposure"] - 0.25) < 1e-12
    bad = normalize_weights({"sharpness": -1, "exposure": "x", "face": float("nan")})
    assert bad == DEFAULT_WEIGHTS                      # nothing usable -> equal weights
    assert normalize_weights(None) == DEFAULT_WEIGHTS


def test_a_heavier_smile_weight_can_change_the_best_photo():
    sharp_one = m(sharp=0.95, expr=0.6)
    smiling_one = m(sharp=0.5, expr=0.95)
    group = [sharp_one, smiling_one]
    equal = combine_group(group)
    assert equal[0] > equal[1]                         # equal weights: the sharper photo wins
    smile_heavy = {"sharpness": 0.1, "exposure": 0.1, "face": 0.1, "eyes": 0.1, "expression": 0.6}
    heavy = combine_group(group, smile_heavy)
    assert heavy[1] > heavy[0]                         # smile counts most: the smiling photo wins


def test_weight_zero_ignores_a_criterion():
    group = [m(sharp=0.9, expo=0.1), m(sharp=0.1, expo=0.9)]
    only_sharp = {"sharpness": 1, "exposure": 0, "face": 0, "eyes": 0, "expression": 0}
    s = combine_group(group, only_sharp)
    assert s == [0.9, 0.1]


def test_all_active_weights_zero_falls_back_to_equal_counting():
    # a group with no faces: face/eyes/expression are inactive; the user put everything on the smile
    group = [m(sharp=0.9, face=None, eyes=None, expr=None), m(sharp=0.2, face=None, eyes=None, expr=None)]
    only_smile = {"sharpness": 0, "exposure": 0, "face": 0, "eyes": 0, "expression": 1}
    s = combine_group(group, only_smile)
    assert s[0] > s[1] and s[0] > 0                    # still ranked (equal counting of sharpness + exposure)


def test_closed_eyes_penalty_follows_the_eyes_weight():
    closed, open_ = m(eyes=0.05, sharp=0.9), m(eyes=0.95, sharp=0.5)
    group = [closed, open_]
    assert combine_group(group)[0] < combine_group(group)[1]                      # penalised by default
    no_eyes = {"sharpness": 1, "exposure": 0, "face": 0, "eyes": 0, "expression": 0}
    assert combine_group(group, no_eyes)[0] > combine_group(group, no_eyes)[1]    # eyes weight 0: no penalty


def test_combine_scores_uses_weights():
    one = m(sharp=1.0, expo=0.0, face=0.0, eyes=0.0, expr=0.0)
    assert combine_scores(one) == 0.2
    assert combine_scores(one, {"sharpness": 1, "exposure": 0, "face": 0, "eyes": 0, "expression": 0}) == 1.0


def test_scoring_info_is_json_and_complete():
    info = json.loads(json.dumps(scoring_info()))
    assert info["criteria"] == list(CRITERIA)
    assert set(info["default_weights"]) == set(CRITERIA)
    for key in ("min_coverage", "neutral", "eyes_closed_threshold", "closed_factor"):
        assert key in info


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_web_page_scores_equal_python_scores():
    """web/js/weights.js (used for the instant re-ranking in the browser) must give the same totals as Python."""
    rng = random.Random(7)

    def val(none_p=0.15):
        return None if rng.random() < none_p else round(rng.random(), 4)

    cases = []
    for _ in range(300):
        n = rng.randint(1, 7)
        metrics = [{k: val(0.4 if k in ("face", "eyes", "expression") else 0.0) for k in CRITERIA} for _ in range(n)]
        raw = [rng.random() * rng.choice([0, 1, 1, 3]) for _ in CRITERIA]
        weights = None if rng.random() < 0.2 else dict(zip(CRITERIA, raw))
        cases.append({"metrics": metrics, "weights": weights})
    py = [combine_group(c["metrics"], c["weights"]) for c in cases]
    out = subprocess.run(["node", str(ROOT / "tests" / "weights_parity.js")], check=True, capture_output=True,
                         text=True, input=json.dumps({"cases": cases, "scoring": scoring_info()})).stdout
    js = json.loads(out)
    assert len(js) == len(py)
    for a, b in zip(py, js):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert abs(x - y) <= 1.5e-4, (a, b)
