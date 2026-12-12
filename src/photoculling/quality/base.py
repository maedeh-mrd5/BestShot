from abc import ABC, abstractmethod
from typing import List, Optional

from ..schemas import ImageAnalysis


class Scorer(ABC):
    """Turns cached per-image measurements into one raw value per image of a group.

    A scorer works on a whole group (not on a single image) because some criteria,
    such as eye openness, need to compare the same person across the images.
    Returning None for an image means 'this criterion does not apply to it'.
    """

    name: str

    @abstractmethod
    def score_group(self, analyses: List[ImageAnalysis]) -> List[Optional[float]]:
        """Return one raw value (or None) for every image of the group."""
