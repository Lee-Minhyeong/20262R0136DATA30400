"""5-fold grouped CV of a LambdaMART reranker on saved validation features."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import KFold

SEED = 42


def recall_at(scores, y, groups, k=10):
    hits, s = 0, 0
    for g in groups:
        order = np.argsort(-scores[s:s + g], kind="stable")[:k]
        hits += y[s:s + g][order].any()
        s += g
    return hits / len(groups)


def main(a):
    d = np.load(a.features)
    X, y, groups, names = d["X"], d["y"], d["groups"], list(d["names"])
    keep = [i for i, n in enumerate(names) if n not in set(a.drop)]
    X = X[:, keep]
    names = [names[i] for i in keep]
    offsets = np.concatenate([[0], np.cumsum(groups)])
    n = len(groups)
    base = recall_at(-X[:, names.index("rrf_rank")], y, groups)
    params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10],
                  learning_rate=0.05, num_leaves=31, min_data_in_leaf=50,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambdarank_truncation_level=20, seed=SEED, deterministic=True,
                  num_threads=4, verbose=-1)
    oof = np.zeros(len(y))
    gains = np.zeros(len(names))
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(np.arange(n)):
        idx = lambda qs: np.concatenate([np.arange(offsets[q], offsets[q + 1]) for q in qs])
        tri, tei = idx(tr), idx(te)
        model = lgb.train(params, lgb.Dataset(X[tri], y[tri], group=groups[tr]),
                          num_boost_round=a.rounds)
        oof[tei] = model.predict(X[tei])
        gains += model.feature_importance("gain")
    r10 = recall_at(oof, y, groups)
    cover = sum(y[offsets[q]:offsets[q + 1]].any() for q in range(n)) / n
    out = {"queries": n, "depth": int(groups[0]), "candidate_recall": cover,
           "rrf_recall_at_10": base, "lambdamart_recall_at_10": r10,
           "lambdamart_recall_at_1": recall_at(oof, y, groups, 1),
           "lambdamart_recall_at_50": recall_at(oof, y, groups, 50),
           "dropped": a.drop,
           "importance": dict(sorted(zip(names, (gains / gains.sum()).round(4).tolist()),
                                     key=lambda kv: -kv[1]))}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("features", type=Path)
    p.add_argument("--rounds", type=int, default=300)
    p.add_argument("--drop", nargs="*", default=[])
    main(p.parse_args())
