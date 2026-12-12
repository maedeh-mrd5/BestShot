from datetime import datetime, timezone
from typing import Optional

from PIL import Image

EXIF_IFD_POINTER = 0x8769
TAG_DATETIME_ORIGINAL = 36867
TAG_SUBSEC_TIME_ORIGINAL = 37521
TAG_DATETIME = 306


def _parse_timestamp(dt_str, subsec) -> Optional[float]:
    """Convert an EXIF datetime string (+ optional sub-seconds) to epoch seconds."""
    try:
        dt = datetime.strptime(str(dt_str).strip(), "%Y:%m:%d %H:%M:%S")
    except (ValueError, TypeError):
        return None
    # EXIF times have no timezone; treat them all as UTC so differences stay correct.
    ts = dt.replace(tzinfo=timezone.utc).timestamp()
    if subsec is not None:
        s = str(subsec).strip()
        if s.isdigit():
            ts += float("0." + s)
    return ts


def read_exif_timestamp(path: str) -> Optional[float]:
    """Return the capture time in epoch seconds, or None if it is unavailable."""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            exif_ifd = exif.get_ifd(EXIF_IFD_POINTER)
    except Exception:
        return None

    dt_str = exif_ifd.get(TAG_DATETIME_ORIGINAL)
    subsec = exif_ifd.get(TAG_SUBSEC_TIME_ORIGINAL)
    if dt_str is None:
        dt_str = exif.get(TAG_DATETIME)  # fallback: generic date/time tag
        subsec = None
    if dt_str is None:
        return None
    return _parse_timestamp(dt_str, subsec)
