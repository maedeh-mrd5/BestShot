from typing import List

import numpy as np

from ..utils import get_device
from .base import FeatureExtractor, l2_normalize, make_image_dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DinoV2Extractor(FeatureExtractor):
    """Global image embedding from DINOv2 (the layer-normed CLS token)."""

    def __init__(self, hf_model_id: str = "facebook/dinov2-small", image_size: int = 224,
                 batch_size: int = 32, num_workers: int = 2, name: str = "dinov2_vits14"):
        self.hf_model_id = hf_model_id
        self.image_size = image_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.name = name
        self._model = None
        self._device = None

    def _load_model(self):
        if self._model is None:
            from transformers import AutoModel
            self._device = get_device()
            print(f"[dinov2] loading '{self.hf_model_id}' on {self._device} ...")
            self._model = AutoModel.from_pretrained(self.hf_model_id).to(self._device).eval()
        return self._model

    def extract(self, paths: List[str]) -> np.ndarray:
        import torch
        from torch.utils.data import DataLoader

        model = self._load_model()
        loader = DataLoader(
            make_image_dataset(paths, self.image_size, IMAGENET_MEAN, IMAGENET_STD),
            batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers,
        )
        use_amp = self._device.type == "cuda"
        chunks = []
        with torch.inference_mode():
            for step, batch in enumerate(loader):
                batch = batch.to(self._device)
                with torch.autocast(device_type=self._device.type, dtype=torch.float16, enabled=use_amp):
                    out = model(pixel_values=batch)
                chunks.append(out.pooler_output.float().cpu().numpy())
                print(f"[dinov2] batch {step + 1}/{len(loader)} done")
        # L2 normalization: cosine distance becomes a simple function of the dot product.
        return l2_normalize(np.concatenate(chunks, axis=0))
