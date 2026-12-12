from dataclasses import asdict, dataclass, field, fields
from typing import Dict, List, Optional


@dataclass
class ImageRecord:
    """Minimal description of one image on disk."""
    path: str                     # absolute path to the image file
    name: str                     # file name (used to match ground-truth annotations)
    timestamp: Optional[float]    # capture time in epoch seconds (None if no EXIF time)


@dataclass
class FaceInfo:
    """Measurements of one detected face (positions and sizes are normalized to [0, 1])."""
    cx: float                                   # bbox center x
    cy: float                                   # bbox center y
    w: float                                    # bbox width
    h: float                                    # bbox height
    confidence: float = 1.0                     # RetinaFace detection confidence
    smile: Optional[float] = None               # P(smiling) from CLIP ViT-B/32 zero-shot, in [0, 1]
    eye_open: Optional[float] = None            # mean P(open) of the measured eyes, in [0, 1] (None = not measurable)
    eye_open_left: Optional[float] = None       # P(open) of the eye on the left side of the image
    eye_open_right: Optional[float] = None      # P(open) of the eye on the right side of the image


_FACE_FIELDS = {f.name for f in fields(FaceInfo)}   # unknown keys of old cache files are ignored


@dataclass
class ImageAnalysis:
    """All per-image measurements. Independent of the group, so it can be cached."""
    sharp_global: float                       # variance of the Laplacian (whole image)
    sharp_face: Optional[float]               # same, on the largest face crop (None = no face)
    exposure: Dict[str, float]                # mean, std, clip_hi, clip_lo
    faces: List[FaceInfo] = field(default_factory=list)
    aesthetic: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ImageAnalysis":
        return ImageAnalysis(
            sharp_global=d["sharp_global"],
            sharp_face=d.get("sharp_face"),
            exposure=d["exposure"],
            faces=[FaceInfo(**{k: v for k, v in f.items() if k in _FACE_FIELDS}) for f in d.get("faces", [])],
            aesthetic=d.get("aesthetic"),
        )


@dataclass
class ScoreBreakdown:
    """Why an image got its total score (this is what the UI shows as the 'reason')."""
    raw: Dict[str, Optional[float]]       # raw criterion values
    scores: Dict[str, Optional[float]]    # normalized 0..1 values (None = criterion inactive in this group)
    total: float
    rank: int                             # 1 = best in its group
    flags: List[str] = field(default_factory=list)


@dataclass
class ScoredImage:
    record: ImageRecord
    breakdown: ScoreBreakdown


@dataclass
class Group:
    group_id: int
    images: List[ScoredImage]             # sorted by rank (best first)
    top_k: int = 3

    def to_dict(self) -> dict:
        return {
            "group_id": self.group_id,
            "best": self.images[0].record.name,
            "suggested": [s.record.name for s in self.images[: self.top_k]],
            "images": [
                {
                    "name": s.record.name,
                    "path": s.record.path,
                    "timestamp": s.record.timestamp,
                    "rank": s.breakdown.rank,
                    "total": s.breakdown.total,
                    "scores": s.breakdown.scores,
                    "raw": s.breakdown.raw,
                    "flags": s.breakdown.flags,
                }
                for s in self.images
            ],
        }
