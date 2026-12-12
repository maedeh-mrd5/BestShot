import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import yaml


def load_config(path: str) -> dict:
    """Load a YAML config file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path: str) -> None:
    """Write JSON (creating parent folders), converting numpy scalars automatically."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


def set_seed(seed: int) -> None:
    """Make runs reproducible (torch is optional, e.g. not needed for the quality steps)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    """Return the GPU if available, otherwise the CPU."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cache_key(path: str, tag: str) -> str:
    """Build a cache key from file path, mtime, size and a tag (model name / settings).

    If the file changes or the tag changes, the key changes, so stale cached
    results are never reused by mistake.
    """
    st = os.stat(path)
    raw = f"{os.path.abspath(path)}|{st.st_mtime_ns}|{st.st_size}|{tag}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
