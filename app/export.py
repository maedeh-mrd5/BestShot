import json
import shutil
from pathlib import Path
from typing import Dict, List


def build_decisions(groups: List[dict], keep: Dict[str, bool]) -> dict:
    """Collect the user's final decisions: which images to keep and which to reject."""
    kept = sorted(n for n, k in keep.items() if k)
    rejected = sorted(n for n, k in keep.items() if not k)
    return {"kept": kept, "rejected": rejected}


def decisions_json(decisions: dict) -> str:
    return json.dumps(decisions, indent=2, ensure_ascii=False)


def copy_kept(kept: List[str], name_to_path: Dict[str, str], dest_dir: str) -> int:
    """Copy the kept images into a new folder (originals are never touched). Returns the count."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for name in kept:
        src = name_to_path.get(name)
        if src and Path(src).exists():
            shutil.copy2(src, dest / name)
            n += 1
    return n
