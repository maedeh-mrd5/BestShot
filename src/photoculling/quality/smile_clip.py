"""Smile detection with CLIP ViT-B/32 (openai/clip-vit-base-patch32), zero-shot: no training, no labels.

How it works
    1. Every face is cut out of the image (a square around the RetinaFace box, with some padding) and
       encoded by the CLIP image encoder.
    2. A few text prompts describe the two classes ("a photo of a person smiling" ... / "a photo of a person
       not smiling" ...). CLIP scores the face against every prompt.
    3. The scores of all prompts are turned into probabilities with one softmax; the probabilities of the
       'smiling' prompts are summed. The result is P(smiling) in [0, 1].

Speed (same numbers as the plain CLIPModel call, much less work)
    * The text prompts never change, so their embeddings are computed ONCE when the model is loaded. The
      old code ran the whole text tower again for every call (every photo).
    * On a GPU the image tower runs in fp16 (weights converted once) instead of autocast, which re-cast
      all weights at every call.
    * classify_patches() takes the face crops of MANY photos at once (see FaceDetector.detect_batch),
      so the GPU gets big batches instead of one or two faces at a time.
"""
from typing import List, Optional, Sequence

import numpy as np

from .crops import crop_square, to_model_input
from .retinaface import DetectedFace

# OpenAI CLIP normalization constants.
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

SMILE_PROMPTS = [
    "a photo of a person smiling",
    "a close-up photo of a happy smiling face",
    "a person laughing with a big smile",
    "a face with a warm friendly smile",
]
NO_SMILE_PROMPTS = [
    "a photo of a person not smiling",
    "a close-up photo of a face with a neutral expression",
    "a serious face with a closed mouth",
    "a person with a sad or angry face",
]


class ClipSmileClassifier:
    """predict(rgb, faces) -> P(smiling) for every face (same order as `faces`).

    classify_patches(patches) -> P(smiling) for ready-made 224x224 face crops (any number, any photos).
    """

    def __init__(self, hf_model_id: str = "openai/clip-vit-base-patch32", face_pad: float = 0.25,
                 batch_size: int = 64, device=None, half: bool = True):
        self.hf_model_id = hf_model_id
        self.face_pad = face_pad
        self.batch_size = batch_size
        self.half = half
        self._device = device
        self._model = None
        self._text = None            # (embedding dim, number of prompts): L2-normalised text embeddings, float32
        self._scale = 100.0          # CLIP's learned temperature, exp(logit_scale)
        self._dtype = None           # torch.float16 when the image tower runs in half precision

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoTokenizer, CLIPModel
            from ..utils import get_device

            self._device = self._device or get_device()
            print(f"[smile] loading CLIP '{self.hf_model_id}' on {self._device} ...")
            model = CLIPModel.from_pretrained(self.hf_model_id).to(self._device).eval()
            tok = AutoTokenizer.from_pretrained(self.hf_model_id)
            tokens = tok(SMILE_PROMPTS + NO_SMILE_PROMPTS, padding=True, return_tensors="pt").to(self._device)
            with torch.inference_mode():
                # the same steps as CLIPModel.get_text_features, but only once
                t = model.text_projection(model.text_model(**tokens).pooler_output).float()
                self._text = (t / t.norm(dim=-1, keepdim=True)).t().contiguous()
            self._scale = float(model.logit_scale.exp())
            if self.half and self._device.type == "cuda":
                model.vision_model.half()
                model.visual_projection.half()
                self._dtype = torch.float16
            self._model = model
        return self._model

    def _encode_images(self, pix):
        """L2-normalised CLIP image embeddings (float32) of a batch of normalised pixel tensors."""
        feats = self._model.visual_projection(self._model.vision_model(pixel_values=pix).pooler_output).float()
        return feats / feats.norm(dim=-1, keepdim=True)

    def face_patches(self, rgb: np.ndarray, faces: Sequence[DetectedFace]) -> List[np.ndarray]:
        """One 224x224 RGB patch per face: a square around the box, enlarged by `face_pad` on every side."""
        return [crop_square(rgb, f.cx, f.cy, max(f.w, f.h) * (1.0 + 2.0 * self.face_pad), 224) for f in faces]

    def classify_patches(self, patches: Sequence[np.ndarray]) -> List[float]:
        """P(smiling) for every 224x224 RGB face patch, in the same order."""
        if len(patches) == 0:
            return []
        import torch

        self._load()
        n_pos = len(SMILE_PROMPTS)
        out: List[float] = []
        with torch.inference_mode():
            for i in range(0, len(patches), self.batch_size):
                x = to_model_input(patches[i:i + self.batch_size], CLIP_MEAN, CLIP_STD)
                pix = torch.from_numpy(x).to(self._device)
                if self._dtype is not None:
                    pix = pix.to(self._dtype)
                # logits = temperature x cosine similarity, exactly what CLIPModel returns as logits_per_image
                probs = ((self._encode_images(pix) @ self._text) * self._scale).softmax(dim=1)
                out.extend(probs[:, :n_pos].sum(dim=1).cpu().tolist())
        return [float(min(max(v, 0.0), 1.0)) for v in out]

    def predict(self, rgb: np.ndarray, faces: Sequence[DetectedFace]) -> List[Optional[float]]:
        if not faces:
            return []
        return self.classify_patches(self.face_patches(rgb, faces))
