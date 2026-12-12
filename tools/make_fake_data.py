"""Create a small synthetic dataset to smoke-test the whole pipeline.

12 scenes x 4 variants. Variants differ in blur, exposure, noise and a tiny shift, and
`annotations_fake.csv` marks the sharp, well-exposed variant as the 'human choice',
so a working pipeline should reach a high hit@1 on this data.
No faces are drawn, so the eyes/expression criteria stay inactive (that path is tested separately).
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fake")
    ap.add_argument("--scenes", type=int, default=12)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    root = Path(args.out)
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    groups, best = {}, {}
    for s in range(args.scenes):
        coarse = rng.integers(0, 255, (6, 6, 3), dtype=np.uint8)
        base = Image.fromarray(coarse).resize((640, 480), Image.BICUBIC)
        draw = ImageDraw.Draw(base)
        for _ in range(12):
            x, y = int(rng.integers(0, 560)), int(rng.integers(0, 400))
            w, h = int(rng.integers(30, 120)), int(rng.integers(30, 120))
            color = tuple(int(c) for c in rng.integers(0, 255, 3))
            (draw.ellipse if rng.random() < 0.5 else draw.rectangle)([x, y, x + w, y + h], fill=color)
        base_arr = np.asarray(base).astype(np.float32)

        names = []
        for v in range(4):
            arr = np.roll(base_arr, shift=int(rng.integers(-5, 6)), axis=1)     # tiny camera shift
            if v == 0:      # the "good" shot: sharp + well exposed
                gain = 1.0
            elif v == 1:    # blurred
                arr = cv2.GaussianBlur(arr, (0, 0), 4.0)
                gain = 1.0
            elif v == 2:    # underexposed
                gain = 0.35
            else:           # overexposed
                gain = 1.9
            arr = np.clip(arr * gain + rng.normal(0, 2, arr.shape), 0, 255).astype(np.uint8)
            name = f"scene{s:02d}_{v}.jpg"
            Image.fromarray(arr).save(img_dir / name, quality=95)
            names.append(name)
        groups[f"scene_{s:03d}"] = names
        best[f"scene_{s:03d}"] = names[0]

    (root / "groups.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")
    with open(root / "annotations_fake.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["annotator", "group_id", "best_image"])
        for g, b in best.items():
            w.writerow(["fake_a", g, b])
            w.writerow(["fake_b", g, b])
    print(f"Created {args.scenes * 4} images, groups.json and annotations_fake.csv in {root}")


if __name__ == "__main__":
    main()
