from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Sequence

import numpy as np

from ..io.loader import load_image
from ..utils import cache_key


class FeatureExtractor(ABC):
    """Interface for all feature extractors (DINOv2, CLIP, pHash, ...)."""

    name: str  # used as the cache sub-folder name

    @abstractmethod
    def extract(self, paths: List[str]) -> np.ndarray:
        """Return an (N, D) float32 array of L2-normalized feature vectors."""


def extract_with_cache(extractor: FeatureExtractor, paths: List[str], cache_dir: str) -> np.ndarray:
    """Extract features for all paths, reusing cached .npy files when possible."""
    out_dir = Path(cache_dir) / "features" / extractor.name
    out_dir.mkdir(parents=True, exist_ok=True)

    keys = [cache_key(p, extractor.name) for p in paths]
    feats = [None] * len(paths)
    missing = []
    for i, k in enumerate(keys):
        f = out_dir / f"{k}.npy"
        if f.exists():
            feats[i] = np.load(f)
        else:
            missing.append(i)

    print(f"[features] {len(paths) - len(missing)} cached, {len(missing)} to extract "
          f"(extractor: {extractor.name})")

    if missing:
        new_feats = extractor.extract([paths[i] for i in missing])
        for i, vec in zip(missing, new_feats):
            np.save(out_dir / f"{keys[i]}.npy", vec)
            feats[i] = vec

    return np.stack(feats).astype(np.float32)


def make_image_dataset(paths: Sequence[str], image_size: int, mean: Sequence[float], std: Sequence[float]):
    """Torch dataset that loads an image and returns a normalized CHW tensor.

    The WHOLE image is resized to (image_size x image_size) with no center crop,
    so no part of the scene is lost.
    """
    import torch
    from PIL import Image
    from torch.utils.data import Dataset

    mean_arr = np.array(mean, dtype=np.float32)
    std_arr = np.array(std, dtype=np.float32)

    class _ImageDataset(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, idx):
            img = load_image(paths[idx]).resize((image_size, image_size), Image.BICUBIC)
            arr = (np.asarray(img, dtype=np.float32) / 255.0 - mean_arr) / std_arr
            return torch.from_numpy(arr.transpose(2, 0, 1))

    return _ImageDataset()


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return (x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
