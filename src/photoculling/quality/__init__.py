from .aesthetic import AestheticScorer
from .eyes import EyesScorer
from .exposure import ExposureScorer
from .expression import ExpressionScorer
from .sharpness import FaceSharpnessScorer, SharpnessScorer


def build_scorers(qcfg: dict) -> dict:
    """Create all scorers, keyed by criterion name (the same names as in ranking.weights)."""
    e, x = qcfg["eyes"], qcfg["exposure"]
    scorers = [
        SharpnessScorer(),
        FaceSharpnessScorer(),
        ExposureScorer(target_mean=x["target_mean"], tolerance=x["tolerance"],
                       clip_limit=x["clip_limit"], contrast_ref=x["contrast_ref"]),
        EyesScorer(closed_prob=e["closed_prob"], open_prob=e["open_prob"]),
        ExpressionScorer(),
        AestheticScorer(),
    ]
    return {s.name: s for s in scorers}
