import os
from pathlib import Path
from typing import List, Optional

from PIL import Image, ImageOps

from ..schemas import ImageRecord
from .exif import read_exif_timestamp

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_image_paths(folder: str) -> List[str]:
    """Recursively list all image files in a folder (sorted for determinism)."""
    paths = [
        str(p) for p in Path(folder).rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(paths)


def load_image(path: str, max_side: Optional[int] = None) -> Image.Image:
    """Load an image as RGB, applying the EXIF orientation tag."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    if max_side is not None:
        img.thumbnail((max_side, max_side))   # keeps aspect ratio, never upscales
    return img


def build_records(folder: str) -> List[ImageRecord]:
    """Create an ImageRecord (path, name, EXIF timestamp) for every image."""
    records = []
    for p in list_image_paths(folder):
        records.append(
            ImageRecord(
                path=os.path.abspath(p),
                name=os.path.basename(p),
                timestamp=read_exif_timestamp(p),
            )
        )
    return records
