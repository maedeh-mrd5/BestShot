from typing import List

import numpy as np
from PIL import Image
from scipy.fft import dctn

from ..io.loader import load_image
from .base import FeatureExtractor


class PHashExtractor(FeatureExtractor):
    """Perceptual hash (pHash) baseline: a classic, non-deep-learning duplicate detector.

    The 64-bit hash is mapped to a vector of +-1/8, which has unit L2 norm. For two
    such vectors, cosine distance = hamming_distance / 32, so the same clustering
    code and distance threshold semantics work for hashes too.
    """

    def __init__(self, name: str = "phash64", hash_size: int = 8, highfreq_factor: int = 4):
        self.name = name
        self.hash_size = hash_size
        self.highfreq_factor = highfreq_factor

    def _vector(self, path: str) -> np.ndarray:
        side = self.hash_size * self.highfreq_factor
        img = load_image(path).convert("L").resize((side, side), Image.LANCZOS)
        dct = dctn(np.asarray(img, dtype=np.float32), type=2, norm="ortho")
        low = dct[: self.hash_size, : self.hash_size]
        bits = low > np.median(low)
        vec = np.where(bits, 1.0, -1.0).flatten() / np.sqrt(bits.size)
        return vec.astype(np.float32)

    def extract(self, paths: List[str]) -> np.ndarray:
        return np.stack([self._vector(p) for p in paths])
