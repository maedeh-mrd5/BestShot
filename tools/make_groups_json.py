"""Build groups.json from a folder layout: <images-dir>/<scene_name>/<image files>."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True, help="folder that contains one sub-folder per scene")
    ap.add_argument("--out", default=None, help="output path (default: <images-dir>/../groups.json)")
    args = ap.parse_args()

    root = Path(args.images_dir)
    out = Path(args.out) if args.out else root.parent / "groups.json"

    groups = {}
    for scene_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        names = sorted(f.name for f in scene_dir.rglob("*")
                       if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
        if names:
            groups[scene_dir.name] = names

    # Images placed directly in the root folder have no scene and are ignored.
    loose = [f.name for f in root.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS]
    if loose:
        print(f"WARNING: {len(loose)} images are not inside a scene folder and were skipped, e.g. {loose[:3]}")

    # Image names must be unique across the whole dataset.
    all_names = [n for names in groups.values() for n in names]
    duplicates = [n for n, c in Counter(all_names).items() if c > 1]
    if duplicates:
        print(f"ERROR: duplicate image names found, rename them first: {duplicates[:10]}")
        sys.exit(1)

    out.write_text(json.dumps(groups, indent=2), encoding="utf-8")
    singletons = sum(1 for v in groups.values() if len(v) == 1)
    print(f"Wrote {out}: {len(groups)} groups, {len(all_names)} images, {singletons} single-image groups")


if __name__ == "__main__":
    main()
