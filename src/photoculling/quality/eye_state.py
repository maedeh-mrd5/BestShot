"""Open / closed eye detection with a ViT-base classifier (dima806/closed_eyes_image_detection).

The model is a ViT-B/16 fine-tuned from google/vit-base-patch16-224-in21k to tell 'openEye' from 'closeEye'
on small images of the area around ONE eye. So for every face two eye crops are cut out with the help of the
RetinaFace landmarks (centered on each eye, rotated so that the line between the eyes is horizontal, side =
crop_scale x the distance between the eyes) and classified separately.

An eye is skipped (None) when it cannot be judged reliably:
    - the eyes are closer than `min_eye_distance_px` pixels (face too small),
    - the head is turned so far that the nose is far off the middle between the eyes (`max_yaw_ratio`).

Speed: on a GPU the weights are converted to fp16 ONCE at load time (autocast re-cast all of them at every
call), and classify_patches() takes the eye crops of many photos at once (see FaceDetector.detect_batch).
"""
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .crops import crop_square, to_model_input
from .retinaface import DetectedFace

VIT_MEAN = (0.5, 0.5, 0.5)       # preprocessor_config.json of the checkpoint
VIT_STD = (0.5, 0.5, 0.5)


def eye_geometry(face: DetectedFace) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """(left eye, right eye, distance, roll angle in degrees, yaw ratio) from the landmarks.

    'left' and 'right' are positions in the image (smaller x = left). The yaw ratio is the offset of the nose
    from the middle between the eyes, measured along the eye line, in units of the eye distance
    (about 0 for a frontal face, grows when the head turns sideways).
    """
    lm = np.asarray(face.landmarks, dtype=np.float64)
    a, b = lm[0], lm[1]
    if a[0] > b[0]:
        a, b = b, a
    v = b - a
    dist = float(np.linalg.norm(v))
    if dist < 1e-6:
        return a, b, 0.0, 0.0, 0.0
    u = v / dist
    yaw = abs(float(np.dot(lm[2] - (a + b) / 2.0, u))) / dist
    angle = float(np.degrees(np.arctan2(v[1], v[0])))
    return a, b, dist, angle, yaw


class EyeStateClassifier:
    """predict(rgb, faces) -> [(P(open) left eye, P(open) right eye), ...]; None where not measurable.

    classify_patches(patches) -> P(open) for ready-made 224x224 eye crops (any number, any photos).
    """

    def __init__(self, hf_model_id: str = "dima806/closed_eyes_image_detection", crop_scale: float = 0.8,
                 min_eye_distance_px: float = 14.0, max_yaw_ratio: float = 0.6, batch_size: int = 64, device=None,
                 half: bool = True):
        self.hf_model_id = hf_model_id
        self.crop_scale = crop_scale
        self.min_eye_distance_px = min_eye_distance_px
        self.max_yaw_ratio = max_yaw_ratio
        self.batch_size = batch_size
        self.half = half
        self._device = device
        self._model = None
        self._dtype = None
        self._open_index = 1

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForImageClassification
            from ..utils import get_device

            self._device = self._device or get_device()
            print(f"[eyes] loading '{self.hf_model_id}' on {self._device} ...")
            model = AutoModelForImageClassification.from_pretrained(self.hf_model_id).to(self._device).eval()
            if self.half and self._device.type == "cuda":
                model.half()
                self._dtype = torch.float16
            label2id = {str(k).lower(): int(v) for k, v in model.config.label2id.items()}
            self._open_index = next((v for k, v in label2id.items() if k.startswith("open")), 1)
            self._model = model
        return self._model

    def eye_patches(self, rgb: np.ndarray, face: DetectedFace) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """(left eye patch, right eye patch), both 224x224 RGB, or None if this face's eyes cannot be judged."""
        a, b, dist, angle, yaw = eye_geometry(face)
        if dist < self.min_eye_distance_px or yaw > self.max_yaw_ratio:
            return None
        side = self.crop_scale * dist
        return (crop_square(rgb, a[0], a[1], side, 224, angle),
                crop_square(rgb, b[0], b[1], side, 224, angle))

    def classify_patches(self, patches: Sequence[np.ndarray]) -> List[float]:
        """P(eye is open) for every 224x224 RGB eye patch, in the same order."""
        if len(patches) == 0:
            return []
        import torch

        model = self._load()
        probs: List[float] = []
        with torch.inference_mode():
            for i in range(0, len(patches), self.batch_size):
                x = to_model_input(patches[i:i + self.batch_size], VIT_MEAN, VIT_STD)
                pix = torch.from_numpy(x).to(self._device)
                if self._dtype is not None:
                    pix = pix.to(self._dtype)
                logits = model(pixel_values=pix).logits
                probs.extend(logits.float().softmax(dim=1)[:, self._open_index].cpu().tolist())
        return [float(p) for p in probs]

    def predict(self, rgb: np.ndarray, faces: Sequence[DetectedFace]) -> List[Tuple[Optional[float], Optional[float]]]:
        result: List[Tuple[Optional[float], Optional[float]]] = [(None, None)] * len(faces)
        patches, owner = [], []                    # owner[k] = (face index, 0 = left eye / 1 = right eye)
        for i, f in enumerate(faces):
            pair = self.eye_patches(rgb, f)
            if pair is not None:
                patches.extend(pair)
                owner.extend([(i, 0), (i, 1)])
        if not patches:
            return result

        vals = [[None, None] for _ in faces]
        for (i, side), p in zip(owner, self.classify_patches(patches)):
            vals[i][side] = float(p)
        return [(v[0], v[1]) for v in vals]
