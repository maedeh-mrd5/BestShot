import numpy as np
from PIL import Image

from evaluation.eval_grouping import evaluate_grouping, make_split, pairwise_prf
from photoculling.grouping.clustering import cluster_features
from photoculling.grouping.pipeline import group_images
from photoculling.grouping.time_window import split_into_time_windows
from photoculling.io.exif import _parse_timestamp, read_exif_timestamp
from photoculling.schemas import ImageRecord


def test_time_windows_basic():
    # gap of 190 s splits the sequence; None goes to its own window
    assert split_into_time_windows([0, 10, 200, 205, None], 60) == [[0, 1], [2, 3], [4]]


def test_time_windows_unsorted_input():
    assert split_into_time_windows([205, 0, 200, 10], 60) == [[1, 3], [2, 0]]


def test_cluster_two_blobs():
    v = np.array([[1, 0], [0.99, 0.01], [0, 1], [0.01, 0.99]], dtype=np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    labels = cluster_features(v, distance_threshold=0.1)
    assert labels[0] == labels[1] and labels[2] == labels[3] and labels[0] != labels[2]


def test_group_images_time_split():
    recs = [ImageRecord("a", "a", t) for t in (0.0, 1.0, 1000.0, 1001.0)]
    feats = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (4, 1))
    with_time = group_images(recs, feats, True, 60, "average", 0.1)
    without_time = group_images(recs, feats, False, 60, "average", 0.1)
    assert len(set(with_time)) == 2
    assert len(set(without_time)) == 1


def test_pairwise_prf_cases():
    true = ["a", "a", "b", "b"]
    assert pairwise_prf(true, [0, 0, 1, 1]) == (1.0, 1.0, 1.0)
    p, r, f1 = pairwise_prf(true, [0, 0, 0, 0])
    assert abs(p - 1 / 3) < 1e-9 and r == 1.0 and abs(f1 - 0.5) < 1e-9
    assert pairwise_prf(true, [0, 1, 2, 3]) == (0.0, 0.0, 0.0)


def test_evaluate_perfect():
    m = evaluate_grouping(["a", "a", "b", "b"], [5, 5, 7, 7])
    assert m["pair_f1"] == 1.0 and m["ari"] == 1.0


def test_make_split_is_a_partition():
    ids = [f"s{i}" for i in range(10)]
    s = make_split(ids, 0.5, 42)
    assert set(s["val"]) | set(s["test"]) == set(ids)
    assert not set(s["val"]) & set(s["test"])
    assert len(s["val"]) == 5


def test_parse_timestamp_subseconds():
    a = _parse_timestamp("2026:10:25 10:00:00", "50")
    b = _parse_timestamp("2026:10:25 10:00:01", None)
    assert abs((b - a) - 0.5) < 1e-6
    assert _parse_timestamp("garbage", None) is None


def test_exif_missing_returns_none(tmp_path):
    p = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(p)
    assert read_exif_timestamp(str(p)) is None


# --------------------------------------------------------------------------- Absorb step
def _unit(angle_deg: float, jitter_deg: float = 0.0) -> np.ndarray:
    a = np.deg2rad(angle_deg + jitter_deg)
    return np.array([np.cos(a), np.sin(a)], dtype=np.float32)


def _absorb_demo_features():
    """A big cluster at 0 degrees (4 images), a pair at 60 degrees (cosine distance ~0.5 from the
    big cluster) and a pair at 150 degrees (far from everything)."""
    angles = [0, 1, 2, 3,       # big cluster: indices 0-3
              60, 61,           # pair near the big one: indices 4-5
              150, 151,         # pair far from everything: indices 6-7
              ]
    return np.stack([_unit(a) for a in angles])


def test_absorb_merges_close_small_cluster_and_keeps_far_one():
    from photoculling.grouping.clustering import absorb_small_clusters
    feats = _absorb_demo_features()
    labels = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    out = absorb_small_clusters(feats, labels, absorb_threshold=0.74, max_small_size=2)
    assert out[4] == out[5] == out[0]          # the pair (distance ~0.5) joined the big cluster
    assert out[6] == out[7] != out[0]          # the pair at 150 degrees (distance ~1.9) stayed alone
    assert sorted(set(out.tolist())) == [0, 1]  # labels are consecutive


def test_absorb_never_merges_small_clusters_with_each_other():
    from photoculling.grouping.clustering import absorb_small_clusters
    feats = np.stack([_unit(a) for a in (0, 1, 2, 3)])
    labels = np.array([0, 0, 1, 2])            # only small clusters, nothing to absorb into
    out = absorb_small_clusters(feats, labels, absorb_threshold=0.74)
    assert len(set(out.tolist())) == 3


def test_absorb_is_independent_of_processing_order():
    from photoculling.grouping.clustering import absorb_small_clusters
    feats = _absorb_demo_features()
    labels = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    perm = np.random.RandomState(0).permutation(len(labels))
    out = absorb_small_clusters(feats, labels, 0.74)
    out_perm = absorb_small_clusters(feats[perm], labels[perm], 0.74)
    # same partition after undoing the permutation
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    back = out_perm[inv]
    same = [(out[i] == out[j]) == (back[i] == back[j]) for i in range(len(out)) for j in range(len(out))]
    assert all(same)


def test_absorb_threshold_boundary_and_singleton():
    from photoculling.grouping.clustering import absorb_small_clusters
    feats = np.stack([_unit(a) for a in (0, 1, 2, 3, 60)])
    labels = np.array([0, 0, 0, 0, 1])         # one singleton at distance ~0.5
    assert len(set(absorb_small_clusters(feats, labels, 0.74).tolist())) == 1
    assert len(set(absorb_small_clusters(feats, labels, 0.30).tolist())) == 2


def test_cluster_features_with_absorb_matches_manual_two_step():
    from photoculling.grouping.clustering import absorb_small_clusters
    feats = _absorb_demo_features()
    plain = cluster_features(feats, 0.459, "average")
    with_absorb = cluster_features(feats, 0.459, "average", absorb_threshold=0.74, absorb_max_size=2)
    assert len(set(plain.tolist())) == 3
    assert len(set(with_absorb.tolist())) == 2
    assert np.array_equal(with_absorb, absorb_small_clusters(feats, plain, 0.74, 2))


def test_group_images_passes_absorb_parameters():
    feats = _absorb_demo_features()
    recs = [ImageRecord(str(i), str(i), None) for i in range(len(feats))]
    labels = group_images(recs, feats, False, 60, "average", 0.459, 0.74, 2)
    assert labels[4] == labels[0] and labels[6] != labels[0]


# --------------------------------------------------------------------------- time windows (web decision)
def test_should_use_time_windows_rules():
    from photoculling.grouping.time_window import should_use_time_windows
    assert should_use_time_windows([1.0, 2.0, 3.0, 4.0])                  # all have a time
    assert should_use_time_windows([1.0, 2.0, None, None])                # exactly half
    assert not should_use_time_windows([1.0, None, None, None])           # too few: cluster everything together
    assert not should_use_time_windows([None, None, None])                # none: cluster everything together
    assert not should_use_time_windows([])


def test_time_windows_split_identical_looking_photos_taken_far_apart():
    feats = np.stack([_unit(0), _unit(1), _unit(0), _unit(1)])            # all four look alike
    recs = [ImageRecord(str(i), str(i), t) for i, t in enumerate([0.0, 5.0, 3600.0, 3605.0])]
    with_windows = group_images(recs, feats, True, 60, "average", 0.4)
    assert with_windows[0] == with_windows[1] and with_windows[2] == with_windows[3]
    assert with_windows[0] != with_windows[2]                              # an hour apart -> separate windows
    no_windows = group_images(recs, feats, False, 60, "average", 0.4)
    assert len(set(no_windows.tolist())) == 1                              # no timestamps used -> one cluster
