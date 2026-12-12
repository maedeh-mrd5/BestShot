"""Learn the criterion weights from human choices on the VAL split (pairwise logistic regression).

Example:
  python scripts/fit_weights.py --images-dir .../images --groups .../groups.json \
      --annotations ".../annotations*.csv" --split-file configs/splits.json
Then evaluate with:  python scripts/run_eval.py ... --weights-file outputs/results/learned_weights.json
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from evaluation.eval_ranking import load_annotations, orders_from_raw, prepare_groups, ranking_metrics
from photoculling.ranking.learned import fit_pairwise_weights, normalized_matrix
from photoculling.ranking.weighted import CRITERIA
from photoculling.utils import load_config, save_json, set_seed

ROOT = _bootstrap.ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--C", type=float, default=1.0, help="inverse regularization strength")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    cache_dir = args.cache_dir or cfg["paths"]["cache_dir"]
    out_dir = Path(args.output_dir or cfg["paths"]["output_dir"]) / "results"
    rcfg = cfg["ranking"]

    items, names, raw = prepare_groups(args.images_dir, args.groups, cfg, cache_dir)
    annotations = load_annotations(args.annotations)
    split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
    val_gids = [g for g in split["val"] if g in raw]
    ann = annotations[annotations["group_id"].isin(val_gids)]
    print(f"[fit] {len(val_gids)} val groups, {len(ann)} human answers")

    train = []
    for _, a in ann.iterrows():
        g = a["group_id"]
        if a["best_image"] in names[g]:
            mat = normalized_matrix(raw[g], CRITERIA, rcfg["min_coverage"], rcfg["min_spread"])
            train.append((mat, names[g].index(a["best_image"])))

    learned = fit_pairwise_weights(train, CRITERIA, C=args.C)
    print("[fit] learned weights:")
    for c, w in learned.items():
        print(f"  {c:15s} {w:.3f}   (config: {rcfg['weights'].get(c, 0):.3f})")

    for label, w in (("config weights ", rcfg["weights"]), ("learned weights", learned)):
        m = ranking_metrics(orders_from_raw(names, raw, rcfg, w, val_gids), ann)
        print(f"[fit] VAL {label}: hit@1={m['hit@1']:.3f}  mrr={m['mrr']:.3f}  (in-sample; check TEST with run_eval.py)")

    save_json({"weights": learned}, str(out_dir / "learned_weights.json"))
    print(f"[done] saved {out_dir / 'learned_weights.json'}")


if __name__ == "__main__":
    main()
