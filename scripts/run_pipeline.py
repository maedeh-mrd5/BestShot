"""Run the full pipeline on a folder of photos and write the grouped + ranked result as JSON.

Example (Kaggle):
  python scripts/run_pipeline.py --images-dir /kaggle/input/my-photos/images \
      --cache-dir /kaggle/working/cache --output-dir /kaggle/working/outputs \
      --grouping-params /kaggle/working/outputs/results/grouping_tuning_dinov2.json
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from photoculling.pipeline import load_grouping_params, load_weights, run_pipeline
from photoculling.utils import load_config, save_json, set_seed

ROOT = _bootstrap.ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--feature", default=None, help="dinov2 | clip | phash (default: from config)")
    ap.add_argument("--grouping-params", default=None, help="JSON written by tune_thresholds.py")
    ap.add_argument("--weights-file", default=None, help="JSON written by fit_weights.py")
    ap.add_argument("--out", default=None, help="output JSON (default: <output-dir>/results/pipeline_result.json)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    cache_dir = args.cache_dir or cfg["paths"]["cache_dir"]
    out_dir = Path(args.output_dir or cfg["paths"]["output_dir"])
    out_path = args.out or str(out_dir / "results" / "pipeline_result.json")

    gp = load_grouping_params(args.grouping_params) if args.grouping_params else None
    weights = load_weights(args.weights_file) if args.weights_file else None
    records, labels, groups = run_pipeline(args.images_dir, cfg, cache_dir, weights, gp, args.feature)

    multi = [g for g in groups if len(g.images) > 1]
    flagged = sum("eyes_closed" in s.breakdown.flags for g in multi for s in g.images)
    save_json({
        "meta": {"n_images": len(records), "n_groups": len(groups), "n_multi_image_groups": len(multi),
                 "grouping": {**cfg["grouping"], **(gp or {})}, "weights": weights or cfg["ranking"]["weights"]},
        "groups": [g.to_dict() for g in groups],
    }, out_path)
    print(f"\n[done] {len(records)} images -> {len(groups)} groups ({len(multi)} with 2+ images); "
          f"{flagged} images flagged 'eyes_closed'")
    print(f"[done] result written to {out_path}")
    print("[next] open it in the Streamlit app: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
