from typing import List

import numpy as np

from ..utils import get_device
from .base import FeatureExtractor, l2_normalize, make_image_dataset

# Used only if the image-processor config of the checkpoint cannot be read.
BEIT_MEAN = (0.5, 0.5, 0.5)
BEIT_STD = (0.5, 0.5, 0.5)


class BeitExtractor(FeatureExtractor):
    """Global image embedding from BEiT-Large (default: microsoft/beit-large-patch16-224).

    The embedding is the model's pooled output: the layer-normed mean of the last-layer
    patch tokens (the CLS token is used instead if the checkpoint has no mean pooling).
    The whole image is resized to image_size x image_size (no center crop), exactly like
    the other extractors, and the vector is L2-normalized so cosine distance = 1 - dot product.
    """

    def __init__(self, hf_model_id: str = "microsoft/beit-large-patch16-224", image_size: int = 224,
                 batch_size: int = 8, num_workers: int = 0, name: str = "beit_large_p16_224"):
        self.hf_model_id = hf_model_id
        self.image_size = image_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.name = name
        self._model = None
        self._device = None
        self._mean = BEIT_MEAN
        self._std = BEIT_STD

    def _load_model(self):
        if self._model is None:
            from transformers import AutoModel
            self._device = get_device()
            print(f"[beit] loading '{self.hf_model_id}' on {self._device} ... "
                  f"(the first time this downloads about 1.2 GB)")
            self._model = AutoModel.from_pretrained(self.hf_model_id).to(self._device).eval()
            # Take the normalization constants from the checkpoint itself when possible.
            try:
                from transformers import AutoImageProcessor
                proc = AutoImageProcessor.from_pretrained(self.hf_model_id)
                self._mean, self._std = tuple(proc.image_mean), tuple(proc.image_std)
            except Exception as e:  # noqa: BLE001
                print(f"[beit] could not read the image processor config ({type(e).__name__}); "
                      f"using mean/std = 0.5")
        return self._model

    @staticmethod
    def _pool(out) -> "object":
        """Pooled embedding; falls back to a manual mean/CLS pooling if the model has no pooler."""
        pooled = getattr(out, "pooler_output", None)
        if pooled is not None:
            return pooled
        hidden = out.last_hidden_state
        return hidden[:, 1:].mean(dim=1) if hidden.shape[1] > 1 else hidden[:, 0]

    def extract(self, paths: List[str]) -> np.ndarray:
        import torch
        from torch.utils.data import DataLoader

        model = self._load_model()
        loader = DataLoader(
            make_image_dataset(paths, self.image_size, self._mean, self._std),
            batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers,
        )
        use_amp = self._device.type == "cuda"
        chunks = []
        with torch.inference_mode():
            for step, batch in enumerate(loader):
                batch = batch.to(self._device)
                with torch.autocast(device_type=self._device.type, dtype=torch.float16, enabled=use_amp):
                    out = model(pixel_values=batch)
                chunks.append(self._pool(out).float().cpu().numpy())
                print(f"[beit] batch {step + 1}/{len(loader)} done")
        return l2_normalize(np.concatenate(chunks, axis=0))
