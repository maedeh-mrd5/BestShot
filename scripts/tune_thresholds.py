"""Tune the clustering threshold on the validation split, then report the test split once.

Example (Kaggle):
  python scripts/tune_thresholds.py \
      --images-dir /kaggle/input/my-photos/images \
      --groups /kaggle/input/my-photos/groups.json \
      --cache-dir /kaggle/working/cache --output-dir /kaggle/working/outputs \
      --feature dinov2          # or: clip | phash
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from evaluation.eval_grouping import evaluate_grouping, load_ground_truth, make_split
from photoculling.features import build_extractor, extract_with_cache
from photoculling.grouping.pipeline import group_images
from photoculling.io.loader import build_records
from photoculling.utils import load_config, save_json, set_seed

ROOT = _bootstrap.ROOT


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--groups", required=True, help="groups.json: {group_id: [image names]}")
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--feature", default=None, help="dinov2 | clip | phash (default: from config)")
    ap.add_argument("--split-file", default=None,
                    help="splits.json path (created if it does not exist)")
    return ap.parse_args()


def run_grouping(records, feats, idx, use_time, gap, linkage, thr):
    """Cluster the subset of images given by `idx` and return predicted labels."""
    return group_images(
        [records[i] for i in idx], feats[idx],
        use_time_window=use_time, time_gap_seconds=gap,
        linkage=linkage, distance_threshold=thr,
    )


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    kind = args.feature or cfg["features"]["extractor"]
    cache_dir = args.cache_dir or cfg["paths"]["cache_dir"]
    out_dir = Path(args.output_dir or cfg["paths"]["output_dir"])
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    split_path = Path(args.split_file) if args.split_file else out_dir / "splits.json"

    # ---- 1. Load images that have ground-truth annotations -------------------------------
    gt = load_ground_truth(args.groups)
    all_records = build_records(args.images_dir)
    records = [r for r in all_records if r.name in gt]
    found = {r.name for r in records}
    missing = [n for n in gt if n not in found]
    n_time = sum(r.timestamp is not None for r in records)
    print(f"[data] {len(all_records)} images in folder, {len(records)} annotated, "
          f"{len(gt)} names in groups.json")
    print(f"[data] {n_time}/{len(records)} annotated images have an EXIF timestamp")
    if missing:
        print(f"[data] WARNING: {len(missing)} annotated names not found, e.g. {missing[:3]}")
    if n_time == 0:
        print("[data] WARNING: no EXIF timestamps; time windows will have no effect.")

    # ---- 2. Extract (or load cached) features --------------------------------------------
    extractor = build_extractor(cfg["features"], kind)
    feats = extract_with_cache(extractor, [r.path for r in records], cache_dir)
    print(f"[features] matrix shape: {feats.shape}")

    # ---- 3. Scene-level val/test split ---------------------------------------------------
    if split_path.exists():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        print(f"[split] loaded existing split from {split_path}")
    else:
        split = make_split(sorted(set(gt[r.name] for r in records)),
                           cfg["tuning"]["val_ratio"], cfg["seed"])
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(json.dumps(split, indent=2), encoding="utf-8")
        print(f"[split] created new split -> {split_path}")
    print(f"[split] val scenes: {len(split['val'])}, test scenes: {len(split['test'])}")

    def subset(group_ids):
        gids = set(group_ids)
        return [i for i, r in enumerate(records) if gt[r.name] in gids]

    val_idx, test_idx = subset(split["val"]), subset(split["test"])
    print(f"[split] val images: {len(val_idx)}, test images: {len(test_idx)}")

    # ---- 4. Grid search on the validation split ------------------------------------------
    t = cfg["tuning"]["thresholds"]
    thresholds = np.round(np.arange(t["start"], t["stop"] + 1e-9, t["step"]), 4)
    settings = [(False, 0)] + [(True, g) for g in cfg["tuning"]["time_gap_options"]]
    linkage = cfg["grouping"]["linkage"]

    val_true = [gt[records[i].name] for i in val_idx]
    rows = []
    for use_time, gap in settings:
        for thr in thresholds:
            pred = run_grouping(records, feats, val_idx, use_time, gap, linkage, thr)
            m = evaluate_grouping(val_true, pred)
            rows.append({"use_time": use_time, "time_gap": gap, "threshold": float(thr), **m})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "results" / f"grouping_val_grid_{kind}.csv", index=False)

    # Best threshold per setting (selected by pairwise F1, ties broken by ARI)
    best_per_setting = (df.sort_values(["pair_f1", "ari"], ascending=False)
                          .groupby(["use_time", "time_gap"], sort=False).head(1)
                          .sort_values("pair_f1", ascending=False))
    cols = ["use_time", "time_gap", "threshold", "pair_precision", "pair_recall",
            "pair_f1", "ari", "nmi", "n_true_groups", "n_pred_groups"]
    print(f"\n[val:{kind}] best threshold for each setting:")
    print(best_per_setting[cols].round(3).to_string(index=False))

    best = best_per_setting.iloc[0]
    best_cfg = {"use_time_window": bool(best["use_time"]),
                "time_gap_seconds": int(best["time_gap"]) if best["use_time"] else cfg["grouping"]["time_gap_seconds"],
                "linkage": linkage, "distance_threshold": float(best["threshold"])}
    print(f"\n[val:{kind}] BEST: {best_cfg}  (pair_f1={best['pair_f1']:.3f}, ari={best['ari']:.3f})")

    # ---- 5. One-time evaluation on the test split ----------------------------------------
    test_true = [gt[records[i].name] for i in test_idx]
    test_pred = run_grouping(records, feats, test_idx, best_cfg["use_time_window"],
                             best_cfg["time_gap_seconds"], linkage, best_cfg["distance_threshold"])
    test_metrics = evaluate_grouping(test_true, test_pred)
    print(f"\n[test:{kind}] metrics with the parameters chosen on val (report these, do not re-tune on test):")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")

    result = {"feature": kind, "best_params": best_cfg, "val": best.to_dict(), "test": test_metrics}
    save_json(result, str(out_dir / "results" / f"grouping_tuning_{kind}.json"))
    print(f"\n[done] saved results to {out_dir / 'results'}")
    print("[next] copy best_params into the 'grouping' section of configs/default.yaml, or pass "
          f"--grouping-params outputs/results/grouping_tuning_{kind}.json to scripts/run_pipeline.py")


if __name__ == "__main__":
    main()
