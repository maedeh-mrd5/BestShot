from .base import FeatureExtractor, extract_with_cache  # noqa: F401


def build_extractor(fcfg: dict, kind: str = None) -> FeatureExtractor:
    """Create a feature extractor from the 'features' section of the config.

    `kind` overrides fcfg['extractor'] (beit | dinov2 | clip | phash).
    """
    kind = kind or fcfg["extractor"]
    sub = fcfg[kind]
    size = fcfg["image_size"]
    if kind == "beit":
        from .beit import BeitExtractor
        return BeitExtractor(hf_model_id=sub["hf_model_id"], image_size=size,
                             batch_size=fcfg["batch_size"], num_workers=fcfg["num_workers"],
                             name=f"{sub['name']}_{size}")
    if kind == "dinov2":
        from .dinov2 import DinoV2Extractor
        return DinoV2Extractor(hf_model_id=sub["hf_model_id"], image_size=size,
                               batch_size=fcfg["batch_size"], num_workers=fcfg["num_workers"],
                               name=f"{sub['name']}_{size}")
    if kind == "clip":
        from .clip import ClipExtractor
        return ClipExtractor(hf_model_id=sub["hf_model_id"], image_size=size,
                             batch_size=fcfg["batch_size"], num_workers=fcfg["num_workers"],
                             name=f"{sub['name']}_{size}")
    if kind == "phash":
        from .phash import PHashExtractor
        return PHashExtractor(name=sub["name"])
    raise ValueError(f"Unknown feature extractor: {kind}")
