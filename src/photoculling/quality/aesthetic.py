from typing import List, Optional

import numpy as np

from ..schemas import ImageAnalysis
from .base import Scorer


class AestheticMeasurer:
    """No-reference image quality / aesthetic score via the optional `pyiqa` package.

    Install with `pip install pyiqa`. Typical metrics: clipiqa, musiq, nima.
    All of them return 'higher = better'.
    """

    def __init__(self, metric: str = "clipiqa"):
        import pyiqa
        import torch
        self._torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.metric = pyiqa.create_metric(metric, device=self.device)

    def measure(self, rgb: np.ndarray) -> float:
        t = self._torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float() / 255.0
        with self._torch.no_grad():
            return float(self.metric(t.to(self.device)).item())


class AestheticScorer(Scorer):
    """Reads the cached aesthetic score (None when the criterion was not computed)."""
    name = "aesthetic"

    def score_group(self, analyses: List[ImageAnalysis]) -> List[Optional[float]]:
        return [a.aesthetic for a in analyses]
