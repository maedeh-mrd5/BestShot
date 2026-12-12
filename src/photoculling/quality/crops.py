"""Small image helpers shared by the face-attribute models (smile and eye state)."""
from typing import Sequence

import cv2
import numpy as np


def crop_square(rgb: np.ndarray, cx: float, cy: float, side: float, out_size: int = 224,
                angle_deg: float = 0.0) -> np.ndarray:
    """Cut a square patch of `side` pixels centered on (cx, cy) and resize it to out_size x out_size.

    angle_deg > 0 rotates the image content counter-clockwise (OpenCV convention) around the center.
    Parts of the patch outside the image are filled by repeating the border pixels.
    """
    side = max(float(side), 2.0)
    m = cv2.getRotationMatrix2D((float(cx), float(cy)), float(angle_deg), out_size / side)
    m[0, 2] += out_size / 2.0 - cx
    m[1, 2] += out_size / 2.0 - cy
    return cv2.warpAffine(rgb, m, (out_size, out_size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def to_model_input(patches: Sequence[np.ndarray], mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """Stack uint8 RGB patches (H, W, 3) into a float32 array (N, 3, H, W): (x / 255 - mean) / std."""
    x = np.stack(patches).astype(np.float32) / 255.0
    x = (x - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))
