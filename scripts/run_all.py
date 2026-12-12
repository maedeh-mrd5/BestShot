"""Run the whole project with ONE command (designed for a Kaggle notebook cell).

Steps:
  1. unit tests (skip with --skip-tests)
  2. compare_features.py : tune the grouping threshold for every feature extractor on VAL,
                           report TEST (this also creates/uses the val/test split)
  3. run_pipeline.py     : group + rank all images with the main extractor -> pipeline_result.json
  4. fit_weights.py + run_eval.py (only if --annotations is given): learn weights on VAL,
                           evaluate suggestions against human choices (val + test)

Example (Kaggle):
  python scripts/run_all.py --images-dir /kaggle/input/ds/images --groups /kaggle/input/ds/groups.json \
      --annotations "/kaggle/input/ds/annotations*.csv" \
      --cache-dir /kaggle/working/cache --output-dir /kaggle/working/outputs
"""
import argparse
import subprocess
import sys
from pathlib import Path

import _bootstrap

ROOT = _bootstrap.ROOT


def run(cmd, title):
    print(f"\n{'=' * 78}\n>>> {title}\n{'=' * 78}", flush=True)
    subprocess.run([sys.executable] + cmd, check=True, cwd=str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--annotations", default=None, help="CSV path or glob with human choices (optional)")
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--output-dir", default="outputs")
    ap.add_argument("--split-file", default=None, help="default: <output-dir>/splits.json")
    ap.add_argument("--features", nargs="+", default=["dinov2", "clip", "phash"])
    ap.add_argument("--main-feature", default="dinov2", help="extractor used for the final pipeline run")
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()

    out = Path(args.output_dir)
    split = args.split_file or str(out / "splits.json")
    common = ["--config", args.config, "--cache-dir", args.cache_dir, "--output-dir", args.output_dir]

    if not args.skip_tests:
        run(["-m", "pytest", "-q", "tests"], "1/4 unit tests")

    run(["scripts/compare_features.py", "--images-dir", args.images_dir, "--groups", args.groups,
         "--split-file", split, "--features", *args.features] + common, "2/4 grouping: tune + compare features")

    tuning = out / "results" / f"grouping_tuning_{args.main_feature}.json"
    run(["scripts/run_pipeline.py", "--images-dir", args.images_dir, "--feature", args.main_feature,
         "--grouping-params", str(tuning)] + common, "3/4 full pipeline (grouping + quality + ranking)")

    if args.annotations:
        eval_args = ["--images-dir", args.images_dir, "--groups", args.groups, "--annotations", args.annotations,
                     "--split-file", split] + common
        run(["scripts/fit_weights.py"] + eval_args, "4a/4 learn criterion weights on VAL")
        run(["scripts/run_eval.py"] + eval_args + ["--weights-file", str(out / "results" / "learned_weights.json")],
            "4b/4 evaluate against human choices")
    else:
        print("\n[skip] no --annotations given: ranking evaluation skipped "
              "(collect choices with tools/make_annotation_app.py first).")
    print(f"\n[all done] results are in {out / 'results'}")


if __name__ == "__main__":
    main()
