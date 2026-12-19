"""Fuse LambdaMART rankings with review-to-review matches against training queries.

A training gold item can be a test answer (confirmed by Kaggle: excluding them
dropped Recall@10 from 0.60 to 0.33). For such items we also have five training
reviews, so a test query is compared with every training query's reviews (TF-IDF
cosine) and each training query votes for its gold item. The two rankings are
combined with weighted RRF. Nothing is removed from the 50,000-item catalog.
"""
import argparse
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold

SEED = 42
PARAMS = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10], learning_rate=0.05,
              num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambdarank_truncation_level=20, seed=SEED, deterministic=True,
              num_threads=4, verbose=-1)


def text(q):
    return " ".join(r["text"] for r in q["reviews"])


def ltr_rankings(train_npz, target_npz, oof):
    tr = dict(np.load(train_npz))
    off = np.concatenate([[0], np.cumsum(tr["groups"])])
    if oof:
        scores = np.zeros(len(tr["y"]))
        n = len(tr["groups"])
        for a, b in KFold(5, shuffle=True, random_state=SEED).split(np.arange(n)):
            ix = lambda qs: np.concatenate([np.arange(off[q], off[q + 1]) for q in qs])
            m = lgb.train(PARAMS, lgb.Dataset(tr["X"][ix(a)], tr["y"][ix(a)], group=tr["groups"][a]), 300)
            scores[ix(b)] = m.predict(tr["X"][ix(b)])
        te = tr
    else:
        m = lgb.train(PARAMS, lgb.Dataset(tr["X"], tr["y"], group=tr["groups"]), 300)
        te = dict(np.load(target_npz))
        scores = m.predict(te["X"])
    out, s = {}, 0
    for qid, cand, g in zip(te["qids"], te["cands"], te["groups"]):
        order = np.argsort(-scores[s:s + g], kind="stable")
        out[str(qid)] = [str(cand[i]) for i in order]
        s += g
    return out


def twin_rankings(queries, bank, depth):
    """Returns {query_id: ([item ids], [similarities])}; similarity = mean of word and
    char TF-IDF cosine (best on the split-review proxy: R@10 0.411 among 20,000)."""
    corpus = [text(q) for q in bank] + [text(q) for q in queries]
    vecs = [TfidfVectorizer(sublinear_tf=True, min_df=2).fit(corpus),
            TfidfVectorizer(sublinear_tf=True, min_df=2, analyzer="char_wb", ngram_range=(3, 5),
                            max_features=1_000_000).fit(corpus)]
    banks = [v.transform([text(q) for q in bank]) for v in vecs]
    items = [q["item_id"] for q in bank]
    out = {}
    for s in range(0, len(queries), 1000):
        chunk = queries[s:s + 1000]
        texts = [text(q) for q in chunk]
        S = sum((v.transform(texts) @ b.T).toarray() for v, b in zip(vecs, banks)) / 2
        for row, q in zip(S, chunk):
            top = np.argsort(-row)[:depth]
            out[q["query_id"]] = ([items[i] for i in top], row[top].tolist())
        print(f"twin search {min(s + 1000, len(queries))}/{len(queries)}", file=sys.stderr, flush=True)
    return out


def fuse(ltr, twin, k, w, tau=None, w_hi=None):
    """Weighted RRF. Twins whose similarity exceeds tau (a high quantile of the
    no-twin similarity distribution measured on validation) get weight w_hi."""
    items, sims = twin
    scores = {}
    for rank, it in enumerate(ltr, 1):
        scores[it] = scores.get(it, 0.0) + 1 / (k + rank)
    for rank, (it, sim) in enumerate(zip(items, sims), 1):
        weight = w_hi if tau is not None and sim >= tau else w
        scores[it] = scores.get(it, 0.0) + weight / (k + rank)
    pos = {it: r for r, it in enumerate(ltr)}
    return sorted(scores, key=lambda it: (-scores[it], pos.get(it, 10**6), it))[:10]


def main(a):
    sys.path.insert(0, str(a.data_dir))
    from kaggle_submission import write_submission

    gold = json.load(open(a.data_dir / "train_gold.json", encoding="utf-8"))
    val_ids = set(json.load(open(a.data_dir / "validation_outputs/validation_query_ids.json")))
    if a.mode == "validate":
        # Validation targets are never training items, so this measures only the cost
        # of the twin votes (how often they push a correct item out of the top 10).
        queries = [q for q in gold if q["query_id"] in val_ids]
        bank = [q for q in gold if q["query_id"] not in val_ids]
        ltr = ltr_rankings(a.train_features, None, oof=True)
        twin = twin_rankings(queries, bank, a.depth)
        target = {q["query_id"]: q["item_id"] for q in queries}
        for w in [0.0] + a.weights:
            r = np.mean([target[q] in fuse(ltr[q], twin[q], a.k, w, a.tau, a.w_hi) for q in ltr])
            print(f"w={w:g}: validation R@10 {r:.4f}")
    else:
        queries = json.load(open(a.data_dir / "test_queries.json", encoding="utf-8"))
        ltr = ltr_rankings(a.train_features, a.test_features, oof=False)
        twin = twin_rankings(queries, gold, a.depth)
        catalog_ids = [it["item_id"] for it in json.load(open(a.data_dir / "catalog.json", encoding="utf-8"))]
        for w in a.weights:
            ranked = {q: fuse(ltr[q], twin[q], a.k, w, a.tau, a.w_hi) for q in ltr}
            out = a.out if a.out else a.out_dir / f"twin_w{w:g}" / "2022320078_final.csv"
            write_submission(queries, catalog_ids, lambda q: ranked[q["query_id"]], out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("validate", "submit"))
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--train-features", type=Path, required=True)
    p.add_argument("--test-features", type=Path)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--k", type=float, default=15)
    p.add_argument("--depth", type=int, default=50)
    p.add_argument("--weights", type=float, nargs="+", default=[0.4])
    p.add_argument("--tau", type=float, default=0.396,
                   help="Twin similarity above which w_hi applies (95th pct of validation no-twin top-1 similarity)")
    p.add_argument("--w-hi", type=float, default=2.0)
    p.add_argument("--out", type=Path, help="Single output CSV (with one weight)")
    main(p.parse_args())
