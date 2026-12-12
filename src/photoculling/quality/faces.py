"""Face analysis: detection + smile + open/closed eyes, each done by its own model.

    face detection   RetinaFace with a MobileNetV2 backbone     (retinaface.py, via the `uniface` package)
    smile            CLIP ViT-B/32, zero-shot text prompts       (smile_clip.py)
    eyes open/closed ViT-base 'closed_eyes_image_detection'      (eye_state.py)

FaceDetector.detect(rgb) returns one FaceInfo per face (see schemas.py).
FaceDetector.detect_batch(images) does the same for MANY photos at once: faces are found photo by photo
(RetinaFace is a small ONNX model), but all the face crops / eye crops of the photos are then given to
CLIP and to the ViT in large batches, which is what keeps a GPU busy.
"""
import time
from typing import List, Optional, Sequence

import numpy as np

from ..schemas import FaceInfo
from .retinaface import DetectedFace, RetinaFaceDetector


def build_face_info(face: DetectedFace, width: int, height: int, smile: Optional[float],
                    eyes: tuple) -> FaceInfo:
    """Combine a detected face (pixels) and its attribute scores into a FaceInfo (normalized positions)."""
    left, right = eyes
    measured = [v for v in (left, right) if v is not None]
    return FaceInfo(
        cx=float(face.cx / width), cy=float(face.cy / height), w=float(face.w / width), h=float(face.h / height),
        confidence=float(face.confidence), smile=smile,
        eye_open=float(np.mean(measured)) if measured else None,
        eye_open_left=left, eye_open_right=right,
    )


class FaceDetector:
    """RetinaFace-MobileNetV2 + CLIP smile + ViT eye state, behind one detect() call.

    The three parts are passed in (so tests can use fakes); FaceDetector.from_config builds the real ones
    from the `quality.faces` section of configs/default.yaml.
    """

    def __init__(self, detector, smile=None, eye_state=None):
        self.detector = detector
        self.smile = smile
        self.eye_state = eye_state
        self.timing = {"detect": 0.0, "smile": 0.0, "eyes": 0.0}      # seconds spent per stage (detect_batch)

    @classmethod
    def from_config(cls, fcfg: dict) -> "FaceDetector":
        from .eye_state import EyeStateClassifier
        from .smile_clip import ClipSmileClassifier

        d, s, e = fcfg["detector"], fcfg["smile"], fcfg["eye_state"]
        fp16 = bool(fcfg.get("fp16", True))               # half precision on a GPU (ignored on a CPU)
        return cls(
            RetinaFaceDetector(min_confidence=d["min_confidence"], nms_threshold=d["nms_threshold"],
                               max_faces=fcfg["max_faces"], min_face_px=d["min_face_px"]),
            ClipSmileClassifier(hf_model_id=s["hf_model_id"], face_pad=s["face_pad"],
                                batch_size=int(s.get("batch_size", 64)), half=fp16),
            EyeStateClassifier(hf_model_id=e["hf_model_id"], crop_scale=e["crop_scale"],
                               min_eye_distance_px=e["min_eye_distance_px"], max_yaw_ratio=e["max_yaw_ratio"],
                               batch_size=int(e.get("batch_size", 64)), half=fp16),
        )

    def load_models(self) -> None:
        """Load the CLIP and ViT weights now (RetinaFace is loaded in its constructor), so the first
        analysis does not have to wait and download problems show up early. One dummy batch is run through
        each model as well, so the GPU kernels are already set up when the first photo arrives."""
        dummy = [np.zeros((224, 224, 3), np.uint8)]
        for part in (self.smile, self.eye_state):
            if part is not None and hasattr(part, "_load"):
                part._load()
                if hasattr(part, "classify_patches"):
                    try:
                        part.classify_patches(dummy)
                    except Exception as e:  # noqa: BLE001 - a failed warm-up must not disable the models
                        print(f"[faces] warm-up of {type(part).__name__} failed ({type(e).__name__}: {e})")

    def detect(self, rgb: np.ndarray) -> List[FaceInfo]:
        """rgb: uint8 array of shape (H, W, 3)."""
        h, w = rgb.shape[:2]
        dets = self.detector.detect(rgb)
        if not dets:
            return []
        smiles = self.smile.predict(rgb, dets) if self.smile is not None else [None] * len(dets)
        eyes = self.eye_state.predict(rgb, dets) if self.eye_state is not None else [(None, None)] * len(dets)
        return [build_face_info(f, w, h, s, e) for f, s, e in zip(dets, smiles, eyes)]

    # ------------------------------------------------------------------ many photos at once
    def detect_batch(self, images: Sequence[np.ndarray]) -> List[List[FaceInfo]]:
        """Same result as [self.detect(rgb) for rgb in images], but the neural classifiers see the faces of all
        the photos together (big batches). images: uint8 arrays of shape (H, W, 3), they may differ in size."""
        if not images:
            return []
        t0 = time.perf_counter()
        dets = [self.detector.detect(rgb) for rgb in images]
        t1 = time.perf_counter()
        smiles = self._smiles_many(images, dets)
        t2 = time.perf_counter()
        eyes = self._eyes_many(images, dets)
        t3 = time.perf_counter()
        self.timing["detect"] += t1 - t0
        self.timing["smile"] += t2 - t1
        self.timing["eyes"] += t3 - t2
        out = []
        for rgb, d, sm, ey in zip(images, dets, smiles, eyes):
            h, w = rgb.shape[:2]
            out.append([build_face_info(f, w, h, si, ei) for f, si, ei in zip(d, sm, ey)])
        return out

    def _smiles_many(self, images, dets) -> List[list]:
        if self.smile is None:
            return [[None] * len(d) for d in dets]
        if not (hasattr(self.smile, "face_patches") and hasattr(self.smile, "classify_patches")):
            return [self.smile.predict(rgb, d) if d else [] for rgb, d in zip(images, dets)]   # simple stand-ins
        patches, counts = [], []
        for rgb, d in zip(images, dets):
            p = self.smile.face_patches(rgb, d) if d else []
            patches.extend(p)
            counts.append(len(p))
        probs = self.smile.classify_patches(patches)
        out, k = [], 0
        for c in counts:
            out.append(list(probs[k:k + c]))
            k += c
        return out

    def _eyes_many(self, images, dets) -> List[list]:
        if self.eye_state is None:
            return [[(None, None)] * len(d) for d in dets]
        if not (hasattr(self.eye_state, "eye_patches") and hasattr(self.eye_state, "classify_patches")):
            return [self.eye_state.predict(rgb, d) if d else [] for rgb, d in zip(images, dets)]
        patches, owner = [], []                     # owner[k] = (photo, face, 0 = left eye / 1 = right eye)
        vals = [[[None, None] for _ in d] for d in dets]
        for ii, (rgb, d) in enumerate(zip(images, dets)):
            for fi, f in enumerate(d):
                pair = self.eye_state.eye_patches(rgb, f)
                if pair is not None:
                    patches.extend(pair)
                    owner.extend([(ii, fi, 0), (ii, fi, 1)])
        for (ii, fi, side), p in zip(owner, self.eye_state.classify_patches(patches)):
            vals[ii][fi][side] = float(p)
        return [[(v[0], v[1]) for v in photo] for photo in vals]
