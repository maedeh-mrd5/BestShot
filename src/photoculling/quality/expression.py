from typing import List, Optional

import numpy as np

from ..schemas import ImageAnalysis
from .base import Scorer


class ExpressionScorer(Scorer):
    """Average smile intensity over the faces of an image, in [0, 1] (CLIP zero-shot P(smiling)).

    This is a simple proxy for 'pleasant expression'. It has a small default weight
    because many people prefer a neutral expression in some photos.
    """
    name = "expression"

    def score_group(self, analyses: List[ImageAnalysis]) -> List[Optional[float]]:
        out: List[Optional[float]] = []
        for a in analyses:
            vals = [f.smile for f in a.faces if f.smile is not None]
            out.append(float(np.mean(vals)) if vals else None)
        return out
