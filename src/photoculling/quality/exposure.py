from typing import Dict, List, Optional

import numpy as np

from ..schemas import ImageAnalysis
from .base import Scorer


def measure_exposure(gray: np.ndarray) -> Dict[str, float]:
    """Brightness statistics of a grayscale image (uint8)."""
    return {
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "clip_hi": float((gray >= 250).mean()),   # fraction of blown-out pixels
        "clip_lo": float((gray <= 5).mean()),     # fraction of crushed-black pixels
    }


class ExposureScorer(Scorer):
    """Exposure quality in [0, 1].

    score = 0.5 * brightness + 0.3 * (1 - clipping penalty) + 0.2 * contrast
      brightness: 1 when the mean is at `target_mean`, falls to 0 at +-`tolerance`
      clipping:   share of blown highlights + crushed shadows, saturating at `clip_limit`
      contrast:   std of brightness, saturating at `contrast_ref`
    """
    name = "exposure"

    def __init__(self, target_mean: float = 125.0, tolerance: float = 90.0,
                 clip_limit: float = 0.15, contrast_ref: float = 50.0):
        self.target_mean = target_mean
        self.tolerance = tolerance
        self.clip_limit = clip_limit
        self.contrast_ref = contrast_ref

    def score_stats(self, s: Dict[str, float]) -> float:
        brightness = 1.0 - min(abs(s["mean"] - self.target_mean) / self.tolerance, 1.0)
        clip_penalty = min((s["clip_hi"] + s["clip_lo"]) / self.clip_limit, 1.0)
        contrast = min(s["std"] / self.contrast_ref, 1.0)
        return 0.5 * brightness + 0.3 * (1.0 - clip_penalty) + 0.2 * contrast

    def score_group(self, analyses: List[ImageAnalysis]) -> List[Optional[float]]:
        return [self.score_stats(a.exposure) for a in analyses]
