"""Evaluate the best-image suggestions against human choices (val and test splits).

Example (Kaggle):
  python scripts/run_eval.py --images-dir .../images --groups .../groups.json \
      --annotations ".../annotations*.csv" --split-file configs/splits.json \
      --cache-dir /kaggle/working/cache --output-dir /kaggle/working/outputs
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from evaluation.ablation import run_ablation
from evaluation.agreement import annotator_agreement
from evaluation.baselines import baseline_orders
from evaluation.eval_ranking import load_annotations, orders_from_raw, prepare_groups, ranking_metrics
from photoculling.pipeline import load_weights
from photoculling.utils import load_config, save_json, set_seed

ROOT = _bootstrap.ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--annotations", required=True, help="CSV path or glob, e.g. 'data/eval_ranking/annotations*.csv'")
    ap.add_argument("--split-file", required=True, help="splits.json created by tune_thresholds.py")
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--weights-file", default=None, help="JSON written by fit_weights.py (default: config weights)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    cache_dir = args.cache_dir or cfg["paths"]["cache_dir"]
    out_dir = Path(args.output_dir or cfg["paths"]["output_dir"]) / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    rcfg = cfg["ranking"]
    weights = load_weights(args.weights_file) if args.weights_file else rcfg["weights"]
    print(f"[eval] weights: { {k: round(v, 3) for k, v in weights.items()} }")

    items, names, raw = prepare_groups(args.images_dir, args.groups, cfg, cache_dir)
    annotations = load_annotations(args.annotations)
    split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
    sizes = {g: len(v) for g, v in names.items()}

    summary = {}
    for split_name in ("val", "test"):
        gids = [g for g in split[split_name] if g in raw]
        ann = annotations[annotations["group_id"].isin(gids)]
        if ann.empty:
            print(f"\n[{split_name}] no annotations for this split, skipped")
            continue
        print(f"\n================ {split_name.upper()}: {len(gids)} groups, {len(ann)} human answers ================")

        rows = {"system": ranking_metrics(orders_from_raw(names, raw, rcfg, weights, gids), ann)}
        for b in ("random", "first", "laplacian"):
            rows[f"baseline: {b}"] = ranking_metrics(baseline_orders(b, items, gids, cfg["seed"]), ann)
        table = pd.DataFrame(rows).T
        table["n_trials"] = table["n_trials"].astype(int)
        print(table.round(3).to_string())
        table.to_csv(out_dir / f"ranking_{split_name}.csv")

        abl = run_ablation(names, raw, weights, rcfg, ann, gids)
        print(f"\n[{split_name}] ablation (leave-one-out and single-criterion):")
        print(abl.round(3).to_string(index=False))
        abl.to_csv(out_dir / f"ablation_{split_name}.csv", index=False)

        agr = annotator_agreement(ann, sizes)
        if agr:
            print(f"\n[{split_name}] annotator agreement (ceiling for any system): "
                  f"observed={agr['observed_agreement']:.3f}, chance={agr['chance_agreement']:.3f}, "
                  f"kappa={agr['kappa']:.3f}")
        summary[split_name] = {"metrics": rows, "agreement": agr}

    save_json({"weights": weights, **summary}, str(out_dir / "ranking_eval.json"))
    print(f"\n[done] results saved in {out_dir}")
    print("[note] tune weights/thresholds on VAL only; report TEST numbers once at the end.")


if __name__ == "__main__":
    main()
