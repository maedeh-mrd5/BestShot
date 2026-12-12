from typing import List, Optional

import cv2
import numpy as np

from ..schemas import FaceInfo, ImageAnalysis
from .base import Scorer


def laplacian_var(gray: np.ndarray) -> float:
    """Variance of the Laplacian: a classic blur measure (low = blurry).

    A light Gaussian blur is applied first so that sensor noise (high ISO) is not
    mistaken for fine detail. Only compare values inside one group (same scene).
    """
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def largest_face(faces: List[FaceInfo]) -> Optional[FaceInfo]:
    return max(faces, key=lambda f: f.w * f.h) if faces else None


def face_crop_sharpness(gray: np.ndarray, face: FaceInfo, size: int = 160, pad: float = 0.15) -> float:
    """Laplacian variance on a face crop resized to a fixed size.

    Resizing makes values comparable between images where the face has a slightly
    different pixel size. Background blur (bokeh) is ignored on purpose.
    """
    h, w = gray.shape[:2]
    x0 = int(max(0.0, face.cx - face.w / 2 - pad * face.w) * w)
    x1 = int(min(1.0, face.cx + face.w / 2 + pad * face.w) * w)
    y0 = int(max(0.0, face.cy - face.h / 2 - pad * face.h) * h)
    y1 = int(min(1.0, face.cy + face.h / 2 + pad * face.h) * h)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return laplacian_var(gray)
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    return laplacian_var(crop)


class SharpnessScorer(Scorer):
    """Global sharpness: standard deviation of the Laplacian (sqrt of the variance)."""
    name = "sharpness"

    def score_group(self, analyses: List[ImageAnalysis]) -> List[Optional[float]]:
        return [float(np.sqrt(a.sharp_global)) for a in analyses]


class FaceSharpnessScorer(Scorer):
    """Sharpness measured on the largest face only (catches motion blur on the subject)."""
    name = "face_sharpness"

    def score_group(self, analyses: List[ImageAnalysis]) -> List[Optional[float]]:
        return [None if a.sharp_face is None else float(np.sqrt(a.sharp_face)) for a in analyses]
