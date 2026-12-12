"""The fast path of the quality analysis: batching, prefetching, the cache, and the threaded web pipeline.

No GPU, no models and no network are needed: the face analyser is replaced by a small fake.
"""
import shutil
import tempfile
import threading
import types
from pathlib import Path

import numpy as np
from PIL import Image

import quality_adapter as qa
import web_server
from photoculling.schemas import FaceInfo


class _FakeAnalyser:
    """Stands for FaceDetector: remembers the size of every detect_batch call, one face per photo."""

    def __init__(self, fail_on_call=None):
        self.batches = []
        self.timing = {"detect": 0.0, "smile": 0.0, "eyes": 0.0}
        self.fail_on_call = fail_on_call
        self.threads = set()

    def detect_batch(self, images):
        self.threads.add(threading.current_thread().name)
        if self.fail_on_call is not None and len(self.batches) == self.fail_on_call:
            raise RuntimeError("boom")
        self.batches.append(len(images))
        return [[FaceInfo(cx=0.5, cy=0.5, w=0.3, h=0.4, smile=0.5, eye_open=0.9,
                          eye_open_left=0.9, eye_open_right=0.9)] for _ in images]

    def detect(self, rgb):
        return self.detect_batch([rgb])[0]


def _make_images(n, folder, size=(120, 90)):
    rng = np.random.default_rng(1)
    paths = []
    for i in range(n):
        p = Path(folder) / f"{i:05d}.png"
        Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(p)
        paths.append(str(p))
    return paths


def _with_fake_analyser(fake, fn):
    saved = qa.get_detector
    qa.get_detector = lambda: fake
    try:
        return fn()
    finally:
        qa.get_detector = saved


def test_prepare_images_batches_caches_and_counts_progress():
    tmp = tempfile.mkdtemp()
    try:
        paths = _make_images(5, tmp)
        fake, done, cache = _FakeAnalyser(), [], {}
        _with_fake_analyser(fake, lambda: qa.prepare_images(paths, lambda: done.append(1), cache, chunk=2, workers=2))
        assert fake.batches == [2, 2, 1] and len(done) == 5 and set(cache) == set(paths)
        sharp, expo, analysis = cache[paths[0]]
        assert 0.0 <= sharp <= 1.0 and 0.0 <= expo <= 1.0 and len(analysis.faces) == 1

        # a second call finds everything in the cache: no photo is measured again
        _with_fake_analyser(fake, lambda: qa.prepare_images(paths, None, cache, chunk=2, workers=2))
        assert fake.batches == [2, 2, 1]

        # score_group on cached photos does not touch the analyser either
        res = _with_fake_analyser(fake, lambda: qa.score_group(paths[:3], None, cache))
        assert len(res) == 3 and all(set(r) == {"sharpness", "exposure", "face", "eyes", "expression"} for r in res)
        assert fake.batches == [2, 2, 1]
        assert res[0]["eyes"] == 1.0 and res[0]["expression"] == 0.5
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_prepare_images_perf_line_reports_this_call_only(capsys=None):
    import contextlib, io

    tmp = tempfile.mkdtemp()
    try:
        paths = _make_images(2, tmp)
        fake = _FakeAnalyser()
        fake.timing = {"detect": 100.0, "smile": 50.0, "eyes": 20.0}      # time spent by EARLIER calls
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _with_fake_analyser(fake, lambda: qa.prepare_images(paths, None, {}, chunk=2, workers=1))
        assert "detect 0.0s" in buf.getvalue() and "100.0" not in buf.getvalue()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_prepare_images_without_face_analysis_still_measures_sharpness_and_exposure():
    tmp = tempfile.mkdtemp()
    try:
        paths = _make_images(3, tmp)
        cache = _with_fake_analyser(None, lambda: qa.prepare_images(paths, None, {}, chunk=2, workers=1))
        assert len(cache) == 3 and all(v[2].faces == [] for v in cache.values())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_decode_matches_the_old_two_step_loading():
    """sharpness/exposure must stay (almost) the same as when the photo was opened twice."""
    from PIL import ImageOps

    tmp = tempfile.mkdtemp()
    try:
        path = _make_images(1, tmp, size=(1200, 900))[0]
        sharp, expo, rgb = qa._decode(path)
        with Image.open(path) as im:                                # the old _load_gray
            im = ImageOps.exif_transpose(im).convert("L")
            im.thumbnail((800, 800))
            old = np.asarray(im, dtype=np.float32)
        assert abs(sharp - qa._sharpness(old)) < 0.01 and abs(expo - qa._exposure(old)) < 0.01
        assert rgb.dtype == np.uint8 and rgb.shape == (768, 1024, 3)          # analysis_max_side = 1024
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _fake_extractor_features(n):
    """First half of the photos look like A, second half like B (cosine distance 1)."""
    f = np.zeros((n, 4), np.float32)
    f[: n // 2, 0] = 1.0
    f[n // 2:, 1] = 1.0
    f[:, 2] = np.linspace(0, 0.01, n)
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def _run_variant_with_fakes(fake, n=6):
    from photoculling.io.loader import build_records

    tmp = tempfile.mkdtemp()
    img_dir = Path(tmp) / "images"
    img_dir.mkdir()
    _make_images(n, img_dir)
    records = build_records(str(img_dir))
    s = {"dir": Path(tmp), "names": {i: f"IMG_{i}.jpg" for i in range(n)}, "times": {}}
    steps = []

    saved = (web_server.get_extractor, web_server.extract_with_cache, qa.get_detector)
    web_server.get_extractor = lambda mode: types.SimpleNamespace(name="fake")
    web_server.extract_with_cache = lambda ex, paths, cache_dir: _fake_extractor_features(len(paths))
    qa.get_detector = lambda: fake
    try:
        out = web_server._run_variant(s, "default", 0.4, records, False, {}, lambda p, l: steps.append((p, l)), 0.05, 0.98)
    finally:
        web_server.get_extractor, web_server.extract_with_cache, qa.get_detector = saved
        shutil.rmtree(tmp, ignore_errors=True)
    return out, steps


def test_run_variant_overlaps_face_analysis_and_gives_the_same_structure():
    fake = _FakeAnalyser()
    out, steps = _run_variant_with_fakes(fake)
    assert len(out["groups"]) == 2 and sorted(len(g["images"]) for g in out["groups"]) == [3, 3]
    for g in out["groups"]:
        assert sum(im["recommended"] for im in g["images"]) == 1
        for im in g["images"]:
            assert im["name"].startswith("IMG_") and set(im["metrics"]) == {"sharpness", "exposure", "face", "eyes", "expression"}
            assert im["metrics"]["eyes"] == 1.0 and 0.0 <= im["score"] <= 1.0
    assert fake.threads == {"quality"}                       # the face analysis ran in its own thread
    ps = [p for p, _ in steps]
    assert min(ps) >= 0.05 and max(ps) <= 0.98 and any("تحلیل چهره" in l for _, l in steps)


def test_run_variant_reports_an_error_of_the_face_thread():
    try:
        _run_variant_with_fakes(_FakeAnalyser(fail_on_call=0))
    except RuntimeError as e:
        assert "boom" in str(e)
    else:
        raise AssertionError("the error of the face thread was swallowed")
