"""Face detection with RetinaFace (MobileNetV2 backbone), through the `uniface` package.

uniface runs the RetinaFace-MobileNetV2 ONNX model (weights from yakhyo/retinaface-pytorch, downloaded
automatically on first use and cached in ~/.uniface/models). For every face it returns a box, a confidence and
5 landmarks (two eyes, nose, two mouth corners); the landmarks are used to cut the eye crops.

Install:  pip install uniface==1.5.3     (this is the version the code was written against; the result
          parser below accepts both the dict output of uniface 1.x and the object output of newer versions)
"""
from dataclasses import dataclass
from typing import Any, List

import cv2
import numpy as np


@dataclass
class DetectedFace:
    """One detected face in PIXEL coordinates of the analysed image."""
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float
    landmarks: np.ndarray            # (5, 2): left eye, right eye, nose, left mouth corner, right mouth corner

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0


def _get(obj: Any, name: str):
    """Read a field from a dict (uniface 1.x) or from an object attribute (newer uniface)."""
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def parse_detections(raw: Any, width: int, height: int, max_faces: int, min_face_px: float,
                     min_confidence: float = 0.0) -> List[DetectedFace]:
    """Convert uniface output into DetectedFace objects (clipped to the image, small faces dropped,
    largest faces first, at most `max_faces`)."""
    out: List[DetectedFace] = []
    for r in raw or []:
        bbox, conf, lms = _get(r, "bbox"), _get(r, "confidence"), _get(r, "landmarks")
        if bbox is None:
            continue
        b = np.asarray(bbox, dtype=np.float64).reshape(-1)[:4]
        x0, y0 = float(np.clip(b[0], 0, width)), float(np.clip(b[1], 0, height))
        x1, y1 = float(np.clip(b[2], 0, width)), float(np.clip(b[3], 0, height))
        if x1 - x0 < min_face_px or y1 - y0 < min_face_px:
            continue
        conf = 1.0 if conf is None else float(conf)
        if conf < min_confidence:
            continue
        if lms is None or np.asarray(lms).size < 10:
            continue                      # no landmarks -> the eyes cannot be cut out
        pts = np.asarray(lms, dtype=np.float64).reshape(-1, 2)[:5]
        out.append(DetectedFace(x0, y0, x1, y1, conf, pts))
    out.sort(key=lambda f: -(f.w * f.h))
    return out[:max_faces]


class RetinaFaceDetector:
    """RetinaFace + MobileNetV2 face detector. detect(rgb) -> List[DetectedFace]."""

    def __init__(self, min_confidence: float = 0.5, nms_threshold: float = 0.4, max_faces: int = 6,
                 min_face_px: float = 24.0):
        try:
            from uniface import RetinaFace
            from uniface.constants import RetinaFaceWeights
        except ImportError as e:
            raise ImportError("the 'uniface' package is needed for RetinaFace-MobileNetV2: "
                              "pip install uniface==1.5.3") from e
        print("[faces] loading RetinaFace (MobileNetV2) ... (the first time this downloads the ONNX weights)")
        self._det = RetinaFace(model_name=RetinaFaceWeights.MNET_V2, conf_thresh=min_confidence,
                               nms_thresh=nms_threshold)
        self.min_confidence = min_confidence
        self.max_faces = max_faces
        self.min_face_px = min_face_px

    def detect(self, rgb: np.ndarray) -> List[DetectedFace]:
        """rgb: uint8 array (H, W, 3). uniface expects BGR (OpenCV convention)."""
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
        return parse_detections(self._det.detect(bgr), w, h, self.max_faces, self.min_face_px, self.min_confidence)
