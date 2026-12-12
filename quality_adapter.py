"""
quality_adapter.py - the single place where the quality scores of the images are computed.

web_server.py calls score_group(paths) for every group. Faces, eyes and expression come from the project code:
    face detection   RetinaFace (MobileNetV2)
    smile            CLIP ViT-B/32, zero-shot
    eyes open/closed ViT-base closed_eyes classifier
    (photoculling.quality.faces.FaceDetector + EyesScorer + ExpressionScorer)

Every image gets a dict with these keys; each value is between 0 and 1, or None:
    sharpness   sharpness
    exposure    exposure balance
    face        face detection   (None if no face was found in any image of the group)
    eyes        how open the eyes are (None if no face with measurable eyes)
    expression  facial expression (P(smiling); None if no face was found)
"""
from __future__ import annotations

import collections
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np

from photoculling.io.loader import load_image
from photoculling.quality.eyes import EyesScorer
from photoculling.quality.expression import ExpressionScorer
from photoculling.schemas import ImageAnalysis
from photoculling.utils import load_config

ROOT = Path(__file__).resolve().parent

# The criteria of the total score, and their default weights: EVERY criterion counts the same (20 % each).
# The user can change the weights in the web UI (results page); the weights always add up to 1 (= 100 %).
# Criteria that are None are left out of the calculation (their weight is shared by the remaining ones).
CRITERIA = ("sharpness", "exposure", "face", "eyes", "expression")
DEFAULT_WEIGHTS = {k: 1.0 / len(CRITERIA) for k in CRITERIA}
WEIGHTS = DEFAULT_WEIGHTS   # old name, kept for compatibility
MIN_COVERAGE = 0.5          # a criterion is active in a group only if at least half of the images have a value
NEUTRAL = 0.5               # value of an image that lacks an active criterion (e.g. its face was not found)
EYES_CLOSED_THR = 0.30      # eyes score below this = closed eyes
CLOSED_FACTOR = 0.3         # the total score of an image with closed eyes is multiplied by this (unless every image of the group has closed eyes)

_cfg = load_config(str(ROOT / "configs" / "default.yaml"))["quality"]
_detector = None
_detector_error: Optional[str] = None
_detector_lock = threading.Lock()


def get_detector():
    """Build the face analyser (RetinaFace + CLIP + ViT) once; if that fails, keep the reason in _detector_error."""
    global _detector, _detector_error
    with _detector_lock:
        if _detector is None and _detector_error is None:
            try:
                from photoculling.quality.faces import FaceDetector
                _detector = FaceDetector.from_config(_cfg["faces"])
                _detector.load_models()        # load CLIP and ViT now, not at the first photo
            except Exception as e:  # noqa: BLE001
                _detector_error = f"{type(e).__name__}: {e}"
                print(f"[quality_adapter] WARNING: face analysis disabled ({_detector_error})")
    return _detector


def face_status() -> Optional[str]:
    """None means healthy; otherwise the start-up error text of the face analysis."""
    get_detector()
    return _detector_error


def _sharpness(gray: np.ndarray) -> float:
    lap = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1]
           + gray[1:-1, :-2] + gray[1:-1, 2:])
    v = float(lap.var())
    return v / (v + 100.0)


def _exposure(gray: np.ndarray) -> float:
    mean = float(gray.mean()) / 255.0
    dark = float((gray < 10).mean())
    bright = float((gray > 245).mean())
    return float(max(0.0, min(1.0, 1.0 - abs(mean - 0.5) * 1.2 - 2.0 * (dark + bright))))


def _decode(path: str) -> tuple:
    """Decode ONE photo ONE time and return (sharpness, exposure, RGB array for the face models).

    (The old code opened every photo twice: once for the grey image, once for the RGB image.) This runs in
    the helper threads of prepare_images(): PIL and numpy release the GIL for most of the work, so several
    photos are decoded while the models are busy with the previous ones.
    """
    img = load_image(path)                                   # RGB, EXIF rotation applied
    grey = img.copy()
    grey.thumbnail((800, 800))
    gray = np.asarray(grey.convert("L"), dtype=np.float32)
    img.thumbnail((_cfg["analysis_max_side"],) * 2)
    return _sharpness(gray), _exposure(gray), np.asarray(img)


def _analysis_of(faces) -> ImageAnalysis:
    return ImageAnalysis(sharp_global=0.0, sharp_face=None, exposure={}, faces=faces)


def _analyze(path: str) -> tuple:
    """Measure one image: (sharpness, exposure, ImageAnalysis with the faces)."""
    sharp, expo, rgb = _decode(path)
    faces = []
    detector = get_detector()
    if detector is not None:
        with _detector_lock:
            faces = detector.detect(rgb)
    return sharp, expo, _analysis_of(faces)


def prepare_images(paths: Sequence[str], on_image: Optional[Callable[[], None]] = None,
                   cache: Optional[dict] = None, chunk: Optional[int] = None,
                   workers: Optional[int] = None) -> dict:
    """Measure ALL the photos and put the results into `cache` (path -> (sharpness, exposure, ImageAnalysis)).

    This is the fast way to do what score_group() would otherwise do photo by photo:
      * the photos are processed in chunks (FACE_CHUNK, default 16);
      * the NEXT chunks are decoded by helper threads (FACE_WORKERS) while the models work on the current one;
      * the faces of a whole chunk go through CLIP and the ViT as one big batch (FaceDetector.detect_batch).
    The measurements do not depend on how the photos are grouped, so this can run before, or at the same time
    as, the feature extraction and the clustering. `on_image` is called once per finished photo.
    """
    cache = {} if cache is None else cache
    todo = [p for p in dict.fromkeys(paths) if p not in cache]
    if not todo:
        return cache
    detector = get_detector()
    chunk = max(1, int(chunk or os.environ.get("FACE_CHUNK", 16)))
    workers = max(1, int(workers or os.environ.get("FACE_WORKERS", min(4, max(1, (os.cpu_count() or 2) - 1)))))
    chunks = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]

    t_start, t_wait = time.perf_counter(), 0.0
    t_before = dict(getattr(detector, "timing", None) or {})     # the detector's timers are cumulative
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="decode") as pool:
        pending: collections.deque = collections.deque()
        nxt = 0

        def submit_next():
            nonlocal nxt
            if nxt < len(chunks):
                pending.append([pool.submit(_decode, p) for p in chunks[nxt]])
                nxt += 1

        for _ in range(2):                                   # two chunks ahead; memory stays small
            submit_next()
        for ch in chunks:
            futures = pending.popleft()
            submit_next()
            t = time.perf_counter()
            decoded = [f.result() for f in futures]          # re-raises a decoding error here
            t_wait += time.perf_counter() - t
            if detector is not None:
                with _detector_lock:
                    faces_per_photo = detector.detect_batch([d[2] for d in decoded])
            else:
                faces_per_photo = [[] for _ in decoded]
            for p, (sharp, expo, _rgb), faces in zip(ch, decoded, faces_per_photo):
                cache[p] = (sharp, expo, _analysis_of(faces))
                if on_image:
                    on_image()

    total = time.perf_counter() - t_start
    timing = getattr(detector, "timing", None)
    extra = (" | " + ", ".join(f"{k} {timing[k] - t_before.get(k, 0.0):.1f}s" for k in ("detect", "smile", "eyes"))
             if timing else "")
    print(f"[perf] {len(todo)} photos analysed in {total:.1f}s ({total / len(todo) * 1000:.0f} ms/photo); "
          f"waited for decoding {t_wait:.1f}s{extra}")
    return cache


def _visible_fraction(f) -> float:
    """Fraction of the face box that lies inside the image (a cut-off face gets a lower score)."""
    x0, x1 = f.cx - f.w / 2, f.cx + f.w / 2
    y0, y1 = f.cy - f.h / 2, f.cy + f.h / 2
    vw = max(0.0, min(x1, 1.0) - max(x0, 0.0))
    vh = max(0.0, min(y1, 1.0) - max(y0, 0.0))
    return float((vw * vh) / (f.w * f.h + 1e-9))


def _face_scores(analyses) -> List[Optional[float]]:
    """Face score: number of faces found / the largest number of faces in the group x how completely the faces are inside the frame.

    If a person turns the head away or is covered, the number of faces of that photo drops and the score falls.
    If no image of the group has a face, every value is None.
    """
    counts = [len(a.faces) for a in analyses]
    top = max(counts) if counts else 0
    if top == 0:
        return [None] * len(analyses)
    out = []
    for a, c in zip(analyses, counts):
        if c == 0:
            out.append(0.0)
        else:
            out.append(float(min(1.0, c / top) * np.mean([_visible_fraction(f) for f in a.faces])))
    return out


def score_group(paths: Sequence[str], on_image: Optional[Callable[[], None]] = None,
                cache: Optional[dict] = None) -> List[dict]:
    """Criterion scores of all images of a group.

    Eyes are judged per face by the ViT classifier, and the group is scored together: the worst face of an
    image decides its eyes score. Photos that are already in `cache` (see prepare_images) are not measured again.
    """
    measured = []
    for p in paths:
        # `cache` (path -> measurements) lets repeated calls reuse the per-image measurements
        # (sharpness, exposure, faces), which do not depend on how the images are grouped.
        if cache is not None and p in cache:
            measured.append(cache[p])
        else:
            m = _analyze(p)
            if cache is not None:
                cache[p] = m
            measured.append(m)
        if on_image:
            on_image()
    analyses = [m[2] for m in measured]

    e = _cfg["eyes"]
    eyes = EyesScorer(closed_prob=e["closed_prob"], open_prob=e["open_prob"]).score_group(analyses)
    expression = ExpressionScorer().score_group(analyses)
    face = _face_scores(analyses)

    out = []
    for (sharp, expo, _an), face_v, eyes_v, expr_v in zip(measured, face, eyes, expression):
        metrics = {
            "sharpness": sharp,
            "exposure": expo,
            "face": face_v,
            "eyes": eyes_v,
            "expression": expr_v,
        }
        out.append({k: (None if v is None else round(float(v), 4)) for k, v in metrics.items()})
    return out


def score_image(path: str) -> dict:
    """Score of a single image (no group comparison)."""
    return score_group([path])[0]


def normalize_weights(weights: Optional[dict] = None) -> dict:
    """Make a complete, valid weight dict: one non-negative number per criterion.

    * None / missing criteria      -> the default (equal) weights are used for the whole dict
    * negative, NaN or non-numbers -> 0 for that criterion
    * the result is scaled so that it adds up to 1 (if every weight is 0, the equal weights are returned)
    """
    if not weights:
        return dict(DEFAULT_WEIGHTS)
    out = {}
    for k in CRITERIA:
        try:
            v = float(weights.get(k, 0.0))
        except (TypeError, ValueError):
            v = 0.0
        out[k] = v if v > 0 and v == v and v != float("inf") else 0.0
    total = sum(out.values())
    if total <= 0:
        return dict(DEFAULT_WEIGHTS)
    return {k: v / total for k, v in out.items()}


def scoring_info() -> dict:
    """Everything the web page needs to recompute the total scores itself when the user moves a weight slider
    (the page re-ranks the photos instantly without a new analysis; web/js/app.js mirrors combine_group())."""
    return {
        "criteria": list(CRITERIA),
        "default_weights": dict(DEFAULT_WEIGHTS),
        "min_coverage": MIN_COVERAGE,
        "neutral": NEUTRAL,
        "eyes_closed_threshold": EYES_CLOSED_THR,
        "closed_factor": CLOSED_FACTOR,
    }


def combine_group(metrics_list: Sequence[dict], weights: Optional[dict] = None) -> List[float]:
    """Total score of every image, taking all images of the group into account (sharpness, exposure, face, eyes, expression).

    `weights` = how much every criterion counts (default: all equal, see DEFAULT_WEIGHTS; any scale is fine,
    they are normalised). A criterion that fewer than half of the images have is left out and the remaining
    criteria share its weight; if every remaining criterion has weight 0, they count equally. An image that lacks
    an active criterion gets the neutral value 0.5. An image with closed eyes is penalized, unless every image of
    the group has closed eyes or the user set the weight of the eyes to 0 (= "I do not care about the eyes").
    """
    n = len(metrics_list)
    w = normalize_weights(weights)
    active = {}
    for key in CRITERIA:
        vals = [m.get(key) for m in metrics_list]
        have = sum(v is not None for v in vals)
        if have and have / n >= MIN_COVERAGE:
            active[key] = vals
    wsum = sum(w[k] for k in active)
    if wsum <= 0:                                   # all the active criteria have weight 0 -> count them equally
        w = {k: 1.0 for k in active}
        wsum = float(len(active)) or 1.0
    scores = [sum(w[k] * (NEUTRAL if v[i] is None else v[i]) for k, v in active.items()) / wsum
              for i in range(n)]

    if w.get("eyes", 0.0) > 0:
        eyes = [m.get("eyes") for m in metrics_list]
        has = [e is not None for e in eyes]
        closed = [e is not None and e < EYES_CLOSED_THR for e in eyes]
        all_closed = any(has) and all(c for c, h in zip(closed, has) if h)
        for i in range(n):
            if closed[i] and not all_closed:
                scores[i] *= CLOSED_FACTOR
    return [round(float(x), 4) for x in scores]


def combine_scores(metrics: dict, weights: Optional[dict] = None) -> float:
    """Weighted combination of the available criteria of ONE image (None values are ignored)."""
    w = normalize_weights(weights)
    total = weight = 0.0
    for key in CRITERIA:
        v = metrics.get(key)
        if v is not None:
            total += w[key] * v
            weight += w[key]
    return round(total / weight, 4) if weight else 0.0


if __name__ == "__main__":
    import sys

    err = face_status()
    print("Face analysis:", "enabled" if err is None else f"disabled -> {err}")
    if len(sys.argv) > 1:
        res = score_group(sys.argv[1:])
        for pth, m, sc in zip(sys.argv[1:], res, combine_group(res)):
            print(Path(pth).name, "| total score:", sc, "|", m)
