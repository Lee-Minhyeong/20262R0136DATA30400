"""Train LambdaMART on all validation features and write the Kaggle submission."""
import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

SEED = 42
PARAMS = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10], learning_rate=0.05,
              num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambdarank_truncation_level=20, seed=SEED, deterministic=True,
              num_threads=4, verbose=-1)


def main(a):
    sys.path.insert(0, str(a.data_dir))
    from kaggle_submission import load_json, write_submission

    tr, te = np.load(a.train_features), np.load(a.test_features)
    assert list(tr["names"]) == list(te["names"]), "feature sets differ"
    model = lgb.train(PARAMS, lgb.Dataset(tr["X"], tr["y"], group=tr["groups"]),
                      num_boost_round=a.rounds)
    raw = model.predict(te["X"])
    # Training gold items may still be test answers, so they are only demoted by a
    # soft penalty (in units of the per-query score standard deviation), never removed.
    seen = {q["item_id"] for q in load_json(a.data_dir / "train_gold.json")}
    queries = load_json(a.data_dir / "test_queries.json")
    catalog_ids = [item["item_id"] for item in load_json(a.data_dir / "catalog.json")]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(a.out.with_suffix(".lgb.txt")))
    for penalty in a.train_penalty:
        ranked, s = {}, 0
        for qid, cand, g in zip(te["qids"], te["cands"], te["groups"]):
            sc = raw[s:s + g].copy()
            mask = np.array([str(c) in seen for c in cand[:g]])
            sc -= penalty * (sc.std() or 1.0) * mask
            order = np.argsort(-sc, kind="stable")[:10]
            ranked[str(qid)] = [str(cand[i]) for i in order]
            s += g
        out = a.out if penalty == 0 else a.out.parent / f"penalty_{penalty:g}" / a.out.name
        write_submission(queries, catalog_ids, lambda q: ranked[q["query_id"]], out)
        share = np.mean([r[0] in seen for r in ranked.values()])
        print(f"penalty {penalty:g}: wrote {out} (top-1 is a training gold item for {share:.1%})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--train-features", type=Path, required=True)
    p.add_argument("--test-features", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=300)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-penalty", type=float, nargs="+", default=[0.0],
                   help="Soft demotions for training gold items; one CSV per value (0 = none)")
    main(p.parse_args())
