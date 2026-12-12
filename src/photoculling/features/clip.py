from typing import List

import numpy as np

from ..utils import get_device
from .base import FeatureExtractor, l2_normalize, make_image_dataset

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class ClipExtractor(FeatureExtractor):
    """Image embedding from OpenAI CLIP (semantic similarity; used as a comparison baseline)."""

    def __init__(self, hf_model_id: str = "openai/clip-vit-base-patch32", image_size: int = 224,
                 batch_size: int = 32, num_workers: int = 2, name: str = "clip_vitb32"):
        self.hf_model_id = hf_model_id
        self.image_size = image_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.name = name
        self._model = None
        self._device = None

    def _load_model(self):
        if self._model is None:
            from transformers import CLIPModel
            self._device = get_device()
            print(f"[clip] loading '{self.hf_model_id}' on {self._device} ...")
            self._model = CLIPModel.from_pretrained(self.hf_model_id).to(self._device).eval()
        return self._model

    def extract(self, paths: List[str]) -> np.ndarray:
        import torch
        from torch.utils.data import DataLoader

        model = self._load_model()
        loader = DataLoader(
            make_image_dataset(paths, self.image_size, CLIP_MEAN, CLIP_STD),
            batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers,
        )
        chunks = []
        with torch.inference_mode():
            for step, batch in enumerate(loader):
                batch = batch.to(self._device)
                # vision tower + projection head (stable across transformers versions)
                pooled = model.vision_model(pixel_values=batch).pooler_output
                emb = model.visual_projection(pooled)
                chunks.append(emb.float().cpu().numpy())
                print(f"[clip] batch {step + 1}/{len(loader)} done")
        return l2_normalize(np.concatenate(chunks, axis=0))
