"""Run grouping tuning for several feature extractors and print one comparison table.

Example:
  python scripts/compare_features.py --images-dir ... --groups ... \
      --cache-dir /kaggle/working/cache --output-dir /kaggle/working/outputs
"""
import argparse
import subprocess
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from photoculling.utils import load_config, load_json

ROOT = _bootstrap.ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--features", nargs="+", default=["dinov2", "clip", "phash"])
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.output_dir or cfg["paths"]["output_dir"])
    split_file = args.split_file or str(out_dir / "splits.json")   # same split for every extractor

    rows = []
    for kind in args.features:
        print(f"\n================ {kind} ================")
        cmd = [sys.executable, str(ROOT / "scripts" / "tune_thresholds.py"),
               "--images-dir", args.images_dir, "--groups", args.groups, "--config", args.config,
               "--output-dir", str(out_dir), "--feature", kind, "--split-file", split_file]
        if args.cache_dir:
            cmd += ["--cache-dir", args.cache_dir]
        subprocess.run(cmd, check=True)

        r = load_json(str(out_dir / "results" / f"grouping_tuning_{kind}.json"))
        bp = r["best_params"]
        rows.append({"feature": kind, "threshold": bp["distance_threshold"],
                     "use_time": bp["use_time_window"], "time_gap": bp["time_gap_seconds"],
                     **{f"test_{k}": v for k, v in r["test"].items() if k in ("pair_precision", "pair_recall", "pair_f1", "ari", "nmi")}})

    df = pd.DataFrame(rows)
    path = out_dir / "results" / "feature_comparison.csv"
    df.to_csv(path, index=False)
    print("\n[compare] test-split results (thresholds chosen on val):")
    print(df.round(3).to_string(index=False))
    print(f"[compare] saved {path}")


if __name__ == "__main__":
    main()
