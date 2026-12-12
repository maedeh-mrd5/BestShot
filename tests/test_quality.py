import sys
import types

import cv2
import numpy as np

from photoculling.quality.crops import crop_square, to_model_input
from photoculling.quality.exposure import ExposureScorer, measure_exposure
from photoculling.quality.eye_state import EyeStateClassifier, eye_geometry
from photoculling.quality.eyes import EyesScorer
from photoculling.quality.faces import FaceDetector, build_face_info
from photoculling.quality.retinaface import DetectedFace, RetinaFaceDetector, parse_detections
from photoculling.quality.sharpness import face_crop_sharpness, laplacian_var
from photoculling.schemas import FaceInfo, ImageAnalysis


def _scene(seed=0):
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(0, 255, (8, 8), dtype=np.uint8), (320, 240), interpolation=cv2.INTER_NEAREST)
    return img


def _analysis(faces=None, sharp=100.0, exposure=None):
    return ImageAnalysis(sharp_global=sharp, sharp_face=None,
                         exposure=exposure or {"mean": 125, "std": 55, "clip_hi": 0.0, "clip_lo": 0.0},
                         faces=faces or [])


def _face(cx, cy, eye_open=None, smile=None):
    return FaceInfo(cx=cx, cy=cy, w=0.2, h=0.3, eye_open=eye_open, eye_open_left=eye_open,
                    eye_open_right=eye_open, smile=smile)


def test_laplacian_blur_lowers_variance():
    sharp = _scene()
    blurred = cv2.GaussianBlur(sharp, (0, 0), 4)
    assert laplacian_var(sharp) > 5 * laplacian_var(blurred)


def test_face_crop_sharpness_runs_and_orders():
    sharp = _scene()
    blurred = cv2.GaussianBlur(sharp, (0, 0), 4)
    face = _face(0.5, 0.5, 0.9)
    assert face_crop_sharpness(sharp, face) > face_crop_sharpness(blurred, face)


def test_exposure_prefers_balanced_image():
    scorer = ExposureScorer()
    base = _scene().astype(np.float32)
    good = scorer.score_stats(measure_exposure(np.clip(base, 0, 255).astype(np.uint8)))
    dark = scorer.score_stats(measure_exposure(np.clip(base * 0.2, 0, 255).astype(np.uint8)))
    bright = scorer.score_stats(measure_exposure(np.clip(base * 3.0, 0, 255).astype(np.uint8)))
    assert good > dark and good > bright
    assert 0.0 <= dark <= 1.0 and 0.0 <= bright <= 1.0


def test_eyes_scorer_closed_vs_open():
    scorer = EyesScorer()
    open_img = _analysis([_face(0.5, 0.5, 0.97)])
    blink_img = _analysis([_face(0.5, 0.5, 0.03)])
    no_face = _analysis([])
    scores = scorer.score_group([open_img, blink_img, no_face])
    assert scores[0] > 0.9 and scores[1] < 0.05 and scores[2] is None


def test_eyes_scorer_worst_face_decides():
    scorer = EyesScorer()
    both_open = _analysis([_face(0.3, 0.5, 0.95), _face(0.7, 0.5, 0.95)])
    one_closed = _analysis([_face(0.3, 0.5, 0.95), _face(0.7, 0.5, 0.02)])
    s = scorer.score_group([both_open, one_closed])
    assert s[0] > 0.9 and s[1] < 0.05


def test_eyes_scorer_wink_is_in_the_middle_and_unmeasured_faces_are_ignored():
    scorer = EyesScorer()
    wink = _analysis([_face(0.5, 0.5, 0.5)])                       # e.g. one eye 0.95, the other 0.05
    unmeasured = _analysis([_face(0.5, 0.5, None)])                # face too small / turned away
    mixed = _analysis([_face(0.3, 0.5, None), _face(0.7, 0.5, 0.95)])
    s = scorer.score_group([wink, unmeasured, mixed])
    assert 0.4 < s[0] < 0.6 and s[1] is None and s[2] > 0.9


def test_expression_scorer_averages_smiles():
    from photoculling.quality.expression import ExpressionScorer
    a = _analysis([_face(0.3, 0.5, 0.9, smile=0.9), _face(0.7, 0.5, 0.9, smile=0.3)])
    b = _analysis([_face(0.5, 0.5, 0.9)])
    s = ExpressionScorer().score_group([a, b])
    assert abs(s[0] - 0.6) < 1e-9 and s[1] is None


# ---------------------------------------------------------------- crops and eye geometry
def test_crop_square_levels_a_tilted_line():
    img = np.zeros((300, 300, 3), np.uint8)
    # a white line through (150,150) tilted 20 degrees clockwise on screen (y grows downwards)
    ang = np.radians(20)
    p0 = (int(150 - 100 * np.cos(ang)), int(150 - 100 * np.sin(ang)))
    p1 = (int(150 + 100 * np.cos(ang)), int(150 + 100 * np.sin(ang)))
    cv2.line(img, p0, p1, (255, 255, 255), 5)
    levelled = crop_square(img, 150, 150, 200, 100, angle_deg=20.0)
    ys, xs = np.nonzero(levelled[..., 0] > 128)
    assert len(xs) > 200
    assert ys.max() - ys.min() <= 12                   # the line is now (almost) horizontal
    untouched = crop_square(img, 150, 150, 200, 100, angle_deg=0.0)
    ys0, _ = np.nonzero(untouched[..., 0] > 128)
    assert ys0.max() - ys0.min() > 30                  # without the rotation it is clearly tilted


def test_crop_square_outside_image_and_size():
    img = np.full((50, 80, 3), 120, np.uint8)
    patch = crop_square(img, 2, 2, 60, 224)            # mostly outside: the border is repeated
    assert patch.shape == (224, 224, 3) and abs(int(patch.mean()) - 120) <= 1


def test_to_model_input_shape_and_range():
    x = to_model_input([np.full((8, 8, 3), 255, np.uint8), np.zeros((8, 8, 3), np.uint8)], (0.5,) * 3, (0.5,) * 3)
    assert x.shape == (2, 3, 8, 8) and x.dtype == np.float32
    assert np.allclose(x[0], 1.0) and np.allclose(x[1], -1.0)


def _det(cx=100, cy=100, size=80, eye_dx=20, tilt=0.0, nose_dx=0.0):
    ang = np.radians(tilt)
    u = np.array([np.cos(ang), np.sin(ang)])
    mid = np.array([cx, cy - 10.0])
    a, b = mid - u * eye_dx, mid + u * eye_dx
    n = np.array([-u[1], u[0]])                           # "down" in the face's own frame
    nose = mid + u * nose_dx + n * 15.0
    lm = np.array([b, a, nose, [cx - 15, cy + 25], [cx + 15, cy + 25]])       # eyes deliberately in swapped order
    return DetectedFace(cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2, 0.99, lm)


def test_eye_geometry_orders_eyes_and_measures_roll_and_yaw():
    a, b, dist, angle, yaw = eye_geometry(_det(eye_dx=20, tilt=10.0))
    assert a[0] < b[0] and abs(dist - 40) < 1e-6 and abs(angle - 10.0) < 1e-6 and yaw < 1e-6
    assert eye_geometry(_det(eye_dx=20, nose_dx=30.0))[4] > 0.7          # head turned: nose far off the middle


def test_eye_patches_skip_small_or_turned_faces():
    cls = EyeStateClassifier(min_eye_distance_px=14, max_yaw_ratio=0.6)
    img = np.zeros((200, 200, 3), np.uint8)
    pair = cls.eye_patches(img, _det(eye_dx=20))
    assert pair is not None and pair[0].shape == (224, 224, 3)
    assert cls.eye_patches(img, _det(eye_dx=5)) is None                  # eyes only 10 px apart
    assert cls.eye_patches(img, _det(eye_dx=20, nose_dx=40)) is None     # profile


# ---------------------------------------------------------------- RetinaFace result parsing
def test_parse_detections_accepts_dicts_and_objects_and_filters():
    lm = np.array([[80, 90], [120, 90], [100, 105], [88, 125], [112, 125]], float)
    as_dict = {"bbox": [60, 60, 140, 150], "confidence": 0.97, "landmarks": lm}
    as_obj = types.SimpleNamespace(bbox=np.array([10, 10, 20, 20]), confidence=0.9, landmarks=lm)   # 10 px: too small
    no_lm = {"bbox": [0, 0, 100, 100], "confidence": 0.9, "landmarks": None}
    big = {"bbox": [-20, -20, 400, 400], "confidence": 0.8, "landmarks": lm}
    faces = parse_detections([as_dict, as_obj, no_lm, big], width=300, height=200, max_faces=5, min_face_px=24)
    assert len(faces) == 2
    assert faces[0].x0 == 0 and faces[0].x1 == 300 and faces[0].y1 == 200          # clipped, largest first
    assert faces[1].landmarks.shape == (5, 2)
    obj_only = parse_detections([types.SimpleNamespace(bbox=[0, 0, 90, 90], confidence=0.9, landmarks=lm)], 300, 200, 5, 24)
    assert len(obj_only) == 1
    assert len(parse_detections([as_dict, big], 300, 200, max_faces=1, min_face_px=24)) == 1
    assert parse_detections(None, 300, 200, 5, 24) == []


def test_retinaface_wrapper_uses_mnet_v2_and_converts_to_bgr():
    calls = {}

    class FakeRetina:
        def __init__(self, model_name=None, conf_thresh=None, nms_thresh=None):
            calls.update(model_name=model_name, conf=conf_thresh, nms=nms_thresh)

        def detect(self, bgr):
            calls["pixel"] = tuple(int(v) for v in bgr[0, 0])
            return [{"bbox": [10, 10, 90, 90], "confidence": 0.9,
                     "landmarks": [[30, 40], [70, 40], [50, 55], [35, 70], [65, 70]]}]

    uni = types.ModuleType("uniface")
    uni.RetinaFace = FakeRetina
    const = types.ModuleType("uniface.constants")
    const.RetinaFaceWeights = types.SimpleNamespace(MNET_V2="MNET_V2")
    saved = {k: sys.modules.get(k) for k in ("uniface", "uniface.constants")}
    sys.modules["uniface"], sys.modules["uniface.constants"] = uni, const
    try:
        det = RetinaFaceDetector(min_confidence=0.6, nms_threshold=0.3, max_faces=3, min_face_px=20)
        rgb = np.zeros((100, 100, 3), np.uint8)
        rgb[..., 0] = 200                                   # pure red in RGB
        faces = det.detect(rgb)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    assert calls["model_name"] == "MNET_V2" and calls["conf"] == 0.6 and calls["nms"] == 0.3
    assert calls["pixel"] == (0, 0, 200)                    # BGR order reached the detector
    assert len(faces) == 1 and faces[0].confidence == 0.9


# ---------------------------------------------------------------- FaceDetector orchestration
class _FakeDetector:
    def detect(self, rgb):
        return [_det(cx=100, cy=80), _det(cx=40, cy=40, size=40, eye_dx=10)]


class _FakeSmile:
    def predict(self, rgb, faces):
        return [0.9, 0.1][: len(faces)]


class _FakeEyes:
    def predict(self, rgb, faces):
        return [(0.95, 0.85), (None, None)][: len(faces)]


def test_face_detector_combines_the_three_models():
    fd = FaceDetector(_FakeDetector(), _FakeSmile(), _FakeEyes())
    faces = fd.detect(np.zeros((200, 200, 3), np.uint8))
    assert len(faces) == 2
    f0, f1 = faces
    assert abs(f0.cx - 0.5) < 1e-9 and abs(f0.cy - 0.4) < 1e-9 and abs(f0.w - 0.4) < 1e-9
    assert f0.smile == 0.9 and abs(f0.eye_open - 0.9) < 1e-9 and f0.eye_open_left == 0.95
    assert f1.smile == 0.1 and f1.eye_open is None and f1.eye_open_right is None
    assert FaceDetector(_FakeDetector()).detect(np.zeros((200, 200, 3), np.uint8))[0].smile is None
    empty = types.SimpleNamespace(detect=lambda rgb: [])
    assert FaceDetector(empty, _FakeSmile(), _FakeEyes()).detect(np.zeros((50, 50, 3), np.uint8)) == []


def test_build_face_info_with_one_measurable_eye():
    f = build_face_info(_det(), 200, 200, 0.4, (None, 0.7))
    assert abs(f.eye_open - 0.7) < 1e-9 and f.eye_open_left is None


def test_analysis_roundtrip_ignores_unknown_old_cache_keys():
    a = _analysis([_face(0.5, 0.5, 0.9, smile=0.8)])
    d = a.to_dict()
    d["faces"][0]["ear"] = 0.3                              # a key written by the old MediaPipe version
    b = ImageAnalysis.from_dict(d)
    assert b.faces[0].smile == 0.8 and b.faces[0].eye_open == 0.9


# ---------------------------------------------------------------- the neural classifiers' control flow
# torch and the Hugging Face models are not needed for these tests: a tiny numpy-backed stand-in for torch and
# fake models are used, so only OUR code (cropping, batching, bookkeeping, probabilities) is tested.
class _T:
    def __init__(self, a):
        self.a = np.asarray(a)

    def to(self, *_a, **_k):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def softmax(self, dim):
        e = np.exp(self.a - self.a.max(axis=dim, keepdims=True))
        return _T(e / e.sum(axis=dim, keepdims=True))

    def sum(self, dim):
        return _T(self.a.sum(axis=dim))

    def tolist(self):
        return self.a.tolist()

    def __getitem__(self, idx):
        return _T(self.a[idx])

    def __matmul__(self, other):
        return _T(self.a @ other.a)

    def __mul__(self, k):
        return _T(self.a * k)


class _Ctx:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _with_fake_torch(fn):
    fake = types.ModuleType("torch")
    fake.from_numpy, fake.inference_mode, fake.autocast = (lambda x: _T(x)), _Ctx, _Ctx
    fake.__spec__ = None
    fake.float16 = "float16"
    saved = sys.modules.get("torch")
    sys.modules["torch"] = fake
    try:
        return fn()
    finally:
        if saved is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved


def _bright_dark_image():
    img = np.zeros((200, 300, 3), np.uint8)
    img[:, :150] = 255                                      # left half white, right half black
    return img


def test_clip_smile_classifier_probabilities_and_order():
    from photoculling.quality.smile_clip import NO_SMILE_PROMPTS, SMILE_PROMPTS, ClipSmileClassifier

    n_pos, n_neg = len(SMILE_PROMPTS), len(NO_SMILE_PROMPTS)

    clf = ClipSmileClassifier(batch_size=1)                 # batch size 1: also tests the batching loop
    clf._model, clf._device, clf._dtype = object(), types.SimpleNamespace(type="cpu"), None
    # text embeddings (dim 2 x 8 prompts): a bright patch is close to the 'smiling' prompts, a dark one to the others
    clf._text = _T(np.concatenate([np.tile([[1.0], [0.0]], (1, n_pos)), np.tile([[-1.0], [0.0]], (1, n_neg))], axis=1))
    clf._scale = 5.0
    clf._encode_images = lambda pix: _T(np.stack([pix.a.mean(axis=(1, 2, 3)), np.zeros(len(pix.a))], axis=1))
    faces = [_det(cx=75, cy=100, size=60), _det(cx=225, cy=100, size=60)]      # bright face, dark face
    probs = _with_fake_torch(lambda: clf.predict(_bright_dark_image(), faces))
    assert len(probs) == 2 and probs[0] > 0.99 and probs[1] < 0.01
    assert clf.predict(_bright_dark_image(), []) == []
    assert clf.classify_patches([]) == []


def test_eye_state_classifier_bookkeeping():
    clf = EyeStateClassifier(batch_size=3, min_eye_distance_px=14)      # batch 3 with 4 eye crops: two batches

    def fake_model(pixel_values):
        s = pixel_values.a.mean(axis=(1, 2, 3))                          # bright crop -> open, dark -> closed
        return types.SimpleNamespace(logits=_T(np.stack([-s * 5, s * 5], axis=1)))   # [closeEye, openEye]

    clf._model, clf._device, clf._open_index = fake_model, types.SimpleNamespace(type="cpu"), 1
    open_face = _det(cx=75, cy=100, size=60, eye_dx=12)                  # on the white half
    closed_face = _det(cx=225, cy=100, size=60, eye_dx=12)               # on the black half
    tiny = _det(cx=75, cy=40, size=30, eye_dx=4)                         # eyes 8 px apart -> not measured
    out = _with_fake_torch(lambda: clf.predict(_bright_dark_image(), [tiny, open_face, closed_face]))
    assert out[0] == (None, None)
    assert out[1][0] > 0.99 and out[1][1] > 0.99
    assert out[2][0] < 0.01 and out[2][1] < 0.01
    assert clf.predict(_bright_dark_image(), [tiny]) == [(None, None)]   # nothing to classify: no model call needed


def test_eye_state_classify_patches_is_what_predict_uses():
    clf = EyeStateClassifier(batch_size=2)

    def fake_model(pixel_values):
        s = pixel_values.a.mean(axis=(1, 2, 3))
        return types.SimpleNamespace(logits=_T(np.stack([-s * 5, s * 5], axis=1)))

    clf._model, clf._device, clf._open_index = fake_model, types.SimpleNamespace(type="cpu"), 1
    patches = [np.full((224, 224, 3), v, np.uint8) for v in (255, 0, 255, 0, 255)]      # 5 patches, batches 2+2+1
    p = _with_fake_torch(lambda: clf.classify_patches(patches))
    assert [round(v) for v in p] == [1, 0, 1, 0, 1]
    assert clf.classify_patches([]) == []


# ---------------------------------------------------------------- many photos at once (FaceDetector.detect_batch)
class _BatchSmile:
    """Smile stand-in with the batch API; remembers how many patches arrived in each call."""
    calls = []

    def face_patches(self, rgb, faces):
        return [np.full((4, 4, 3), int(rgb.mean()), np.uint8) for _ in faces]

    def classify_patches(self, patches):
        type(self).calls.append(len(patches))
        return [float(p.mean()) / 255.0 for p in patches]


class _BatchEyes:
    calls = []

    def eye_patches(self, rgb, face):
        return None if face.w < 50 else (np.full((4, 4, 3), 255, np.uint8), np.full((4, 4, 3), 0, np.uint8))

    def classify_patches(self, patches):
        type(self).calls.append(len(patches))
        return [float(p.mean()) / 255.0 for p in patches]


class _TwoSizesDetector:
    def detect(self, rgb):
        small = rgb.mean() > 100                      # 'bright' photos get the small (not measurable) second face
        return [_det(cx=100, cy=80), _det(cx=40, cy=40, size=40, eye_dx=10)] if small else [_det(cx=100, cy=80)]


def test_detect_batch_sends_all_crops_in_one_call_and_matches_detect():
    _BatchSmile.calls, _BatchEyes.calls = [], []
    fd = FaceDetector(_TwoSizesDetector(), _BatchSmile(), _BatchEyes())
    dark = np.full((200, 200, 3), 50, np.uint8)
    bright = np.full((200, 200, 3), 200, np.uint8)
    out = fd.detect_batch([dark, bright, dark])
    assert [len(f) for f in out] == [1, 2, 1]
    assert _BatchSmile.calls == [4] and _BatchEyes.calls == [6]       # ONE call each: 4 faces, 3 measurable faces x 2 eyes
    assert abs(out[0][0].smile - 50 / 255) < 1e-9 and abs(out[1][0].smile - 200 / 255) < 1e-9
    assert out[1][0].eye_open_left == 1.0 and out[1][0].eye_open_right == 0.0 and abs(out[1][0].eye_open - 0.5) < 1e-9
    assert out[1][1].eye_open is None                                  # the small face: eyes not judged
    assert set(fd.timing) == {"detect", "smile", "eyes"} and fd.detect_batch([]) == []


def test_detect_batch_falls_back_to_predict_for_simple_stand_ins():
    fd = FaceDetector(_FakeDetector(), _FakeSmile(), _FakeEyes())
    batch = fd.detect_batch([np.zeros((200, 200, 3), np.uint8)] * 2)
    single = fd.detect(np.zeros((200, 200, 3), np.uint8))
    assert batch[0] == single and batch[1] == single
    no_models = FaceDetector(_FakeDetector()).detect_batch([np.zeros((200, 200, 3), np.uint8)])
    assert no_models[0][0].smile is None and no_models[0][0].eye_open is None


def test_detect_batch_equals_detect_with_the_real_classifier_classes():
    """Same crops, same order: the batch path must give exactly what the one-photo path gives."""
    smile = types.SimpleNamespace(face_patches=lambda rgb, faces: [np.full((2, 2, 3), 30 * (i + 1), np.uint8) for i, _ in enumerate(faces)],
                                  classify_patches=lambda ps: [float(p.mean()) / 255 for p in ps],
                                  predict=lambda rgb, faces: [30 * (i + 1) / 255 for i, _ in enumerate(faces)])
    fd = FaceDetector(_FakeDetector(), smile, _FakeEyes())
    img = np.zeros((200, 200, 3), np.uint8)
    assert fd.detect_batch([img, img])[1] == fd.detect(img)
