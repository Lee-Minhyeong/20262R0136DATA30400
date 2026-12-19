"""Final submission (Kaggle public LB 0.79333) from saved retrieval and cross-encoder outputs.

Pipeline
  1. LambdaMART features (ltr_features.py) for two candidate sets:
       old: BERT-IDF dense + BM25 RRF top-100, ELECTRA CE (ce_v2 epoch 1) scores
       new: hard-negative dense (hn_epoch_2) + BM25 RRF top-200, ELECTRA CE (ce_v2_cont) scores
     plus the new set re-scored with CE v3, CE v4 and ELECTRA-large after epochs 1, 2 and 4
     (only the 3 CE columns change).
  2. Seven LambdaMART rankers (old, new, v3, v4, large1, large2, large3), each trained on the 2,000 held-out
     validation queries: 7 leaves, 150 rounds, average of 5 seeds.
  3. Review-to-review "twin" search against the 20,000 training instances
     (word + char TF-IDF cosine), with a hubness correction computed inside the
     training bank only: sim - 1.0 * mean(top-10 bank-to-bank similarity).
  4. Weighted RRF (k=15): ELECTRA-large rankers (epochs 1, 2, 4) 0.35 each, base rankers 1:1:2:2 (sum 0.3), hn2 dense 0.2,
     twins 0.5 (2.5 when raw twin similarity >= 0.396).

Only provided data are used. Test labels are never touched; test reviews are used
only as unlabeled text (TF-IDF vocabulary), which the assignment allows.
"""
import argparse
import json
import math
import pickle
import random
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

LTR_SEEDS = [42, 1, 2, 3, 4]
W_LARGE = 0.35  # weight of each ELECTRA-large LambdaMART (epochs 1, 2, 4); base rankers use 0.05/0.05/0.1/0.1
W_TWIN, W_TWIN_HI = 0.5, 2.5  # twin RRF weight, and weight when raw twin similarity >= 0.396
HERE = Path(__file__).resolve().parent


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def build_features(a, split, dense, bm25, depth, ce, out):
    if out.exists():
        print(f"reuse {out}", flush=True)
        return
    cmd = [sys.executable, str(HERE / "ltr_features.py"), "--data-dir", str(a.data_dir),
           "--split", str(a.data_dir / "validation_outputs/validation_query_ids.json"),
           "--dense", str(dense), "--bm25", str(bm25), "--depth", str(depth),
           "--ce-scores", str(ce), "--out", str(out)]
    if split == "test":
        cmd += ["--queries", str(a.data_dir / "test_queries.json")]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def swap_ce(src, ce_path, out):
    """Same candidates and features as src; only the three CE columns are recomputed."""
    if out.exists():
        print(f"reuse {out}", flush=True)
        return
    d = dict(np.load(src))
    X = d["X"].copy()
    ce = {r["query_id"]: dict(zip(r["item_ids"], r["scores"])) for r in load_jsonl(ce_path)}
    s = 0
    for qid, cand, g in zip(d["qids"], d["cands"], d["groups"]):
        qs = ce[str(qid)]
        vals = np.array([qs.get(str(it), min(qs.values())) for it in cand[:g]])
        order = np.empty(g)
        order[np.argsort(-vals, kind="stable")] = np.arange(1, g + 1)
        X[s:s + g, -3] = vals
        X[s:s + g, -2] = vals - vals.max()
        X[s:s + g, -1] = np.log(order)
        s += g
    d["X"] = X
    np.savez_compressed(out, **d)


def ltr_ranking(train_npz, test_npz):
    tr, te = dict(np.load(train_npz)), dict(np.load(test_npz))
    total = np.zeros(len(te["X"]))
    for seed in LTR_SEEDS:
        params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10], learning_rate=0.05,
                      num_leaves=7, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
                      bagging_freq=1, lambdarank_truncation_level=20, seed=seed, deterministic=True,
                      num_threads=4, verbose=-1)
        model = lgb.train(params, lgb.Dataset(tr["X"], tr["y"], group=tr["groups"]), 150)
        total += model.predict(te["X"])
    out, s = {}, 0
    for qid, cand, g in zip(te["qids"], te["cands"], te["groups"]):
        order = np.argsort(-total[s:s + g], kind="stable")
        out[str(qid)] = [str(cand[i]) for i in order]
        s += g
    return out


def twin_search(gold, test, alpha=1.0, k_hub=10, depth=50):
    text = lambda q: " ".join(r["text"] for r in q["reviews"])
    corpus = [text(q) for q in gold] + [text(q) for q in test]
    vecs = [TfidfVectorizer(sublinear_tf=True, min_df=2).fit(corpus),
            TfidfVectorizer(sublinear_tf=True, min_df=2, analyzer="char_wb", ngram_range=(3, 5),
                            max_features=1_000_000).fit(corpus)]
    banks = [v.transform([text(q) for q in gold]) for v in vecs]
    items = [q["item_id"] for q in gold]
    n = len(gold)
    hub = np.zeros(n)
    for s in range(0, n, 1000):
        M = sum((b[s:s + 1000] @ b.T).toarray() for b in banks) / 2
        M[np.arange(M.shape[0]), np.arange(s, s + M.shape[0])] = -1
        hub[s:s + 1000] = -np.sort(-M, axis=1)[:, :k_hub].mean(1)
        print(f"twin hubness {min(s + 1000, n)}/{n}", flush=True)
    out = {}
    for s in range(0, len(test), 1000):
        chunk = test[s:s + 1000]
        S = sum((v.transform([text(q) for q in chunk]) @ b.T).toarray() for v, b in zip(vecs, banks)) / 2
        for row, q in zip(S, chunk):
            top = np.argsort(-(row - alpha * hub))[:depth]
            out[q["query_id"]] = ([items[i] for i in top], row[top].tolist())
        print(f"twin search {min(s + 1000, len(test))}/{len(test)}", flush=True)
    return out


def fuse(lists, twin, tie, k=15, w_twin=0.4, tau=0.396, w_hi=2.0):
    scores = {}
    for ranking, weight in lists:
        for rank, it in enumerate(ranking, 1):
            scores[it] = scores.get(it, 0.0) + weight / (k + rank)
    for rank, (it, sim) in enumerate(zip(*twin), 1):
        scores[it] = scores.get(it, 0.0) + (w_hi if sim >= tau else w_twin) / (k + rank)
    pos = {it: r for r, it in enumerate(tie)}
    return sorted(scores, key=lambda it: (-scores[it], pos.get(it, 10**6), it))[:10]


def cached(path, make):
    if path.exists():
        print(f"reuse {path}", flush=True)
        return pickle.load(open(path, "rb"))
    value = make()
    pickle.dump(value, open(path, "wb"))
    return value


def main(a):
    a.data_dir, a.inputs, a.work, a.out = (x.resolve() for x in (a.data_dir, a.inputs, a.work, a.out))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.work.mkdir(parents=True, exist_ok=True)
    W, I, V = a.work, a.inputs, a.data_dir / "validation_outputs/bert_idf_best"
    build_features(a, "val", V / "dense_top200.jsonl", V / "bm25_top200.jsonl", 100,
                   I / "val_ce_scores.jsonl", W / "val_old.npz")
    build_features(a, "test", I / "test_dense_top200.jsonl", I / "test_bm25_top200.jsonl", 100,
                   I / "test_ce_scores.jsonl", W / "test_old.npz")
    build_features(a, "val", I / "val_hn2_dense_top200.jsonl", V / "bm25_top200.jsonl", 200,
                   I / "val_ce200_hn2.jsonl", W / "val_new.npz")
    build_features(a, "test", I / "test_hn2_dense_top200.jsonl", I / "test_bm25_top200.jsonl", 200,
                   I / "test_ce200_hn2.jsonl", W / "test_new.npz")
    for tag in ("v3", "v4", "large1", "large2", "large3"):
        swap_ce(W / "val_new.npz", I / f"val_ce200_{tag}.jsonl", W / f"val_{tag}.npz")
        swap_ce(W / "test_new.npz", I / f"test_ce200_{tag}.jsonl", W / f"test_{tag}.npz")

    gold = json.load(open(a.data_dir / "train_gold.json", encoding="utf-8"))
    test = json.load(open(a.data_dir / "test_queries.json", encoding="utf-8"))
    rank = cached(W / "ltr_rankings.pkl", lambda: {
        tag: ltr_ranking(W / f"val_{tag}.npz", W / f"test_{tag}.npz") for tag in ("old", "new", "v3", "v4")})
    for tag in ("large1", "large2", "large3"):
        rank[tag] = cached(W / f"ltr_{tag}.pkl", lambda: ltr_ranking(W / f"val_{tag}.npz", W / f"test_{tag}.npz"))
    twins = cached(W / "twins.pkl", lambda: twin_search(gold, test))
    hn2 = {r["query_id"]: r["item_ids"] for r in load_jsonl(I / "test_hn2_dense_top200.jsonl")}

    final = {}
    for q in test:
        qid = q["query_id"]
        lists = [(rank["old"][qid], 0.05), (rank["new"][qid], 0.05),
                 (rank["v3"][qid], 0.1), (rank["v4"][qid], 0.1),
                 (hn2[qid], 0.2)] + [(rank[t][qid], W_LARGE) for t in ("large1", "large2", "large3")]
        final[qid] = fuse(lists, twins[qid], rank["large2"][qid], w_twin=W_TWIN, w_hi=W_TWIN_HI)

    sys.path.insert(0, str(a.data_dir))
    from kaggle_submission import write_submission
    catalog_ids = [x["item_id"] for x in json.load(open(a.data_dir / "catalog.json", encoding="utf-8"))]
    write_submission(test, catalog_ids, lambda q: final[q["query_id"]], a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("."))
    p.add_argument("--inputs", type=Path, default=Path("artifacts"),
                   help="Saved dense/BM25 rankings and cross-encoder scores")
    p.add_argument("--work", type=Path, default=Path("outputs/final_work"))
    p.add_argument("--out", type=Path, default=Path("outputs/final/2022320078_final.csv"))
    main(p.parse_args())
