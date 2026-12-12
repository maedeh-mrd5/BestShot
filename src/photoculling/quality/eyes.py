from typing import List, Optional

from ..schemas import ImageAnalysis
from .base import Scorer


def _ramp(x: float, lo: float, hi: float) -> float:
    """0 at or below `lo`, 1 at or above `hi`, linear in between."""
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    return float(min(max((x - lo) / (hi - lo), 0.0), 1.0))


class EyesScorer(Scorer):
    """How open the eyes are, in [0, 1]; the WORST face of the image decides.

    Every face has `eye_open`: the mean probability, from the ViT eye-state classifier, that its eyes are
    open. That probability is stretched with a ramp (<= closed_prob -> 0, >= open_prob -> 1) so that a
    confident 'open' gives 1 and a confident 'closed' gives 0. A wink (one eye open, one closed) lands in the
    middle. Faces whose eyes could not be judged (too small, head turned away) are ignored; images without any
    judged face get None.
    """
    name = "eyes"

    def __init__(self, closed_prob: float = 0.2, open_prob: float = 0.8):
        self.closed_prob, self.open_prob = closed_prob, open_prob

    def score_group(self, analyses: List[ImageAnalysis]) -> List[Optional[float]]:
        out: List[Optional[float]] = []
        for a in analyses:
            scores = [_ramp(f.eye_open, self.closed_prob, self.open_prob) for f in a.faces if f.eye_open is not None]
            out.append(float(min(scores)) if scores else None)
        return out
