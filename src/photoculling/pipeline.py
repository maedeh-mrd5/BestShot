"""End-to-end pipeline: images -> features -> groups -> quality measurements -> ranking."""
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .features import build_extractor, extract_with_cache
from .grouping.pipeline import group_images
from .io.loader import build_records, load_image
from .quality import build_scorers
from .quality.exposure import measure_exposure
from .quality.sharpness import face_crop_sharpness, laplacian_var, largest_face
from .ranking.weighted import rank_group
from .schemas import Group, ImageAnalysis, ImageRecord, ScoredImage
from .utils import cache_key, load_json, save_json


# --------------------------------------------------------------------------- measurements
def make_measurers(qcfg: dict):
    """Create the optional heavy measurers (face detector, aesthetic model).

    If a package is missing, a warning is printed and the criterion is skipped
    instead of crashing the whole run.
    """
    detector = None
    if qcfg["faces"]["enabled"]:
        try:
            from .quality.faces import FaceDetector
            detector = FaceDetector.from_config(qcfg["faces"])
            detector.load_models()
        except Exception as e:  # noqa: BLE001
            print(f"[quality] WARNING: face analysis disabled ({type(e).__name__}: {e}). "
                  f"Install it with `pip install uniface==1.5.3 transformers torch`.")
    aesthetic = None
    if qcfg["aesthetic"]["enabled"]:
        try:
            from .quality.aesthetic import AestheticMeasurer
            aesthetic = AestheticMeasurer(qcfg["aesthetic"]["metric"])
        except Exception as e:  # noqa: BLE001
            print(f"[quality] WARNING: aesthetic score disabled ({type(e).__name__}: {e}). "
                  f"Install it with `pip install pyiqa`.")
    return detector, aesthetic


def analysis_tag(qcfg: dict, has_faces: bool, has_aesthetic: bool) -> str:
    """Cache tag: any setting that changes the measurements must appear here."""
    s, f = qcfg["sharpness"], qcfg["faces"]
    faces = (f"retina{f['detector']['min_confidence']}_{f['detector']['min_face_px']}_{f['max_faces']}"
             f"_clip{f['smile']['face_pad']}_eye{f['eye_state']['crop_scale']}_{f['eye_state']['max_yaw_ratio']}"
             if has_faces else "off")
    return (f"q2_s{qcfg['analysis_max_side']}_f{faces}"
            f"_a{qcfg['aesthetic']['metric'] if has_aesthetic else 'none'}"
            f"_c{s['face_crop_size']}_{s['face_pad']}")


def analyze_image(record: ImageRecord, qcfg: dict, detector=None, aesthetic=None) -> ImageAnalysis:
    """Measure everything about one image (independent of its group)."""
    img = load_image(record.path, max_side=qcfg["analysis_max_side"])
    rgb = np.asarray(img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = detector.detect(rgb) if detector is not None else []
    face = largest_face(faces)
    s = qcfg["sharpness"]
    return ImageAnalysis(
        sharp_global=laplacian_var(gray),
        sharp_face=face_crop_sharpness(gray, face, s["face_crop_size"], s["face_pad"]) if face else None,
        exposure=measure_exposure(gray),
        faces=faces,
        aesthetic=aesthetic.measure(rgb) if aesthetic is not None else None,
    )


def compute_analyses(records: Sequence[ImageRecord], cfg: dict, cache_dir: str) -> List[ImageAnalysis]:
    """Analyze all images, reusing cached JSON files when possible."""
    qcfg = cfg["quality"]
    detector, aesthetic = make_measurers(qcfg)
    tag = analysis_tag(qcfg, detector is not None, aesthetic is not None)
    out_dir = Path(cache_dir) / "analysis" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    results: List[Optional[ImageAnalysis]] = [None] * len(records)
    todo = []
    for i, r in enumerate(records):
        f = out_dir / f"{cache_key(r.path, tag)}.json"
        if f.exists():
            results[i] = ImageAnalysis.from_dict(load_json(str(f)))
        else:
            todo.append((i, f))
    print(f"[quality] {len(records) - len(todo)} cached, {len(todo)} to analyze "
          f"(faces: {'on' if detector else 'off'}, aesthetic: {'on' if aesthetic else 'off'})")

    for n, (i, f) in enumerate(todo, 1):
        results[i] = analyze_image(records[i], qcfg, detector, aesthetic)
        save_json(results[i].to_dict(), str(f))
        if n % 25 == 0 or n == len(todo):
            print(f"[quality] analyzed {n}/{len(todo)}")
    return results  # type: ignore[return-value]


# --------------------------------------------------------------------------- ranking
def raw_scores(analyses: Sequence[ImageAnalysis], scorers: dict) -> Dict[str, List[Optional[float]]]:
    """Raw criterion values for the images of ONE group."""
    return {name: s.score_group(list(analyses)) for name, s in scorers.items()}


def rank_raw(raw: Dict[str, list], rcfg: dict, weights: Optional[Dict[str, float]] = None):
    """Rank one group given its raw criterion values (weights default to the config)."""
    return rank_group(raw, weights or rcfg["weights"], rcfg["min_coverage"], rcfg["min_spread"],
                      rcfg["eyes_closed_threshold"], rcfg["eyes_closed_penalty"])


def build_groups(records: Sequence[ImageRecord], analyses: Sequence[ImageAnalysis], labels: np.ndarray,
                 cfg: dict, weights: Optional[Dict[str, float]] = None) -> List[Group]:
    """Score every image inside its group and return groups with images sorted best-first."""
    scorers = build_scorers(cfg["quality"])
    rcfg = cfg["ranking"]
    groups = []
    for lab in sorted(set(int(l) for l in labels)):
        idx = [i for i, l in enumerate(labels) if int(l) == lab]
        raw = raw_scores([analyses[i] for i in idx], scorers)
        breakdowns = rank_raw(raw, rcfg, weights)
        scored = [ScoredImage(records[i], b) for i, b in zip(idx, breakdowns)]
        scored.sort(key=lambda s: s.breakdown.rank)
        groups.append(Group(lab, scored, rcfg["top_k"]))
    return groups


# --------------------------------------------------------------------------- full run
def load_grouping_params(path: str) -> dict:
    """Read the best grouping parameters written by scripts/tune_thresholds.py."""
    d = load_json(path)
    return d.get("best_params", d)


def run_pipeline(images_dir: str, cfg: dict, cache_dir: str, weights: Optional[Dict[str, float]] = None,
                 grouping_params: Optional[dict] = None, feature: Optional[str] = None,
                 names: Optional[Sequence[str]] = None) -> Tuple[List[ImageRecord], np.ndarray, List[Group]]:
    """Run everything and return (records, group labels, groups with ranked images)."""
    records = build_records(images_dir)
    if names is not None:
        keep = set(names)
        records = [r for r in records if r.name in keep]
    print(f"[pipeline] {len(records)} images; {sum(r.timestamp is not None for r in records)} have EXIF time")

    extractor = build_extractor(cfg["features"], feature)
    feats = extract_with_cache(extractor, [r.path for r in records], cache_dir)

    g = {**cfg["grouping"], **(grouping_params or {})}
    absorb = g.get("absorb") or {}
    absorb_thr = absorb.get("distance_threshold") if absorb.get("enabled") else None
    labels = group_images(records, feats, g["use_time_window"], g["time_gap_seconds"],
                          g["linkage"], g["distance_threshold"], absorb_thr, absorb.get("max_size", 2))
    print(f"[pipeline] {len(set(labels.tolist()))} groups "
          f"(threshold={g['distance_threshold']}, absorb={absorb_thr}, time_window={g['use_time_window']})")

    analyses = compute_analyses(records, cfg, cache_dir)
    groups = build_groups(records, analyses, labels, cfg, weights)
    return records, labels, groups


def load_weights(path: str) -> Dict[str, float]:
    """Read criterion weights from a JSON file ({"weights": {...}} or a plain dict)."""
    d = load_json(path)
    return d.get("weights", d)
