from pathlib import Path

from photoculling.features import build_extractor
from photoculling.utils import load_config

CFG = load_config(str(Path(__file__).resolve().parents[1] / "configs" / "default.yaml"))


def test_default_extractor_is_beit_large():
    ex = build_extractor(CFG["features"])
    assert type(ex).__name__ == "BeitExtractor"
    assert ex.hf_model_id == "microsoft/beit-large-patch16-224"
    assert ex.image_size % 16 == 0           # BEiT uses 16x16 patches


def test_default_grouping_is_average_linkage_with_absorb():
    g = CFG["grouping"]
    assert g["linkage"] == "average"
    assert abs(g["distance_threshold"] - 0.4) < 1e-9
    assert g["absorb"]["enabled"] is True
    assert abs(g["absorb"]["distance_threshold"] - 0.74) < 1e-9
    assert g["absorb"]["max_size"] == 2


def test_web_grouping_is_beit_agglomerative_average_plus_absorb():
    modes = CFG["modes"]
    assert set(modes) == {"default"}                        # one grouping only
    m = modes["default"]
    assert m["extractor"] == "beit" and m["linkage"] == "average"
    assert abs(m["distance_threshold"] - 0.4) < 1e-9
    assert m["absorb"]["enabled"] and abs(m["absorb"]["distance_threshold"] - 0.74) < 1e-9
    assert m["absorb"]["max_size"] == 2
    assert type(build_extractor(CFG["features"], m["extractor"])).__name__ == "BeitExtractor"
