"""Build LambdaMART features for RRF candidates (CPU only).

Inputs: catalog.json, train_gold.json, category_taxonomy.txt, the fixed validation
split, and saved dense/BM25/RRF top-200 rankings for a query set.
Every candidate is ranked over the full 50,000-item catalog; no item is ever
filtered out, and no feature depends on whether an item appears in train_gold.

Review text is processed locally only. Nothing is logged or sent anywhere.
"""
import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import KFold

SEED = 42
TOKEN = re.compile(r"\w+")
MODEL_ID = re.compile(r"(?<![a-z0-9])[a-z0-9]+(?:[-_/][a-z0-9]+)*(?![a-z0-9])")
NUM_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*(inch|in|ft|feet|oz|lb|lbs|ml|l|qt|quart|cup|cups|cm|mm|pack|pcs|piece|pieces|count|ct|gallon|gal|w|v|mah)\b")
FIELDS = ("title", "store", "features", "description")
FEATURE_NAMES = [
    "rrf_rank", "dense_rank", "bm25_rank", "rrf_score", "log_dense_rank", "log_bm25_rank",
    "in_dense", "in_bm25", "bm25_score", "bm25_score_norm", "bm25_title_score",
    "max_review_bm25", "mean_review_bm25", "reviews_hit_title",
    "title_idf_cover", "store_in_reviews", "model_id_match", "spec_match",
    "cat_leaf_sim", "cat_top_sim", "cat_mid_sim", "product_len", "has_description",
]


def tokens(text):
    return TOKEN.findall((text or "").lower())


def load_rankings(path):
    return {r["query_id"]: r["item_ids"] for r in map(json.loads, open(path, encoding="utf-8"))}


def fuse(dense, bm25, k, dense_weight):
    """Weighted RRF, identical to evaluate_rrf.fuse (ties broken by dense rank, then id)."""
    scores = Counter()
    for ranking, weight in ((dense, dense_weight), (bm25, 1.0)):
        for rank, item in enumerate(ranking, start=1):
            scores[item] += weight / (k + rank)
    pos = {item: rank for rank, item in enumerate(dense)}
    return sorted(scores, key=lambda item: (-scores[item], pos.get(item, len(dense)), item))


def model_ids(text):
    out = set()
    for tok in MODEL_ID.findall((text or "").lower()):
        tok = re.sub(r"[-_/]", "", tok)
        if len(tok) >= 4 and any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok):
            out.add(tok)
    return out


def specs(text):
    return {(float(v), u) for v, u in NUM_UNIT.findall((text or "").lower())}


class FieldBM25:
    """BM25 restricted to scoring given candidates (no full-catalog search needed)."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.tf = [Counter(d) for d in docs]
        lens = np.array([len(d) for d in docs], dtype=float)
        avg = lens.mean() or 1.0
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log1p((n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.norm = k1 * (1 - b + b * lens / avg)
        self.k1 = k1

    def score(self, query_counts, index):
        tf, norm, s = self.tf[index], self.norm[index], 0.0
        for t, q in query_counts.items():
            f = tf.get(t)
            if f:
                s += q * self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return s


def category_models(gold, train_ids, catalog, index_of):
    """Review->category and product->category distributions over leaf/mid/top levels.

    Product predictions are out-of-fold for every product with a known label, so
    seen and unseen products get predictions of the same kind.
    """
    train = [q for q in gold if q["query_id"] in train_ids]
    labels = {"leaf": [q["category_path"] for q in train]}
    labels["mid"] = [" > ".join(p.split(" > ")[:2]) for p in labels["leaf"]]
    labels["top"] = [p.split(" > ")[0] for p in labels["leaf"]]
    review_docs = [" ".join(r["text"] for r in q["reviews"]) for q in train]
    rv = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=60_000)
    Xr = rv.fit_transform(review_docs)
    product_docs = [" ".join(it.get(f) or "" for f in FIELDS) for it in catalog]
    pv = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=60_000)
    Xp_all = pv.fit_transform(product_docs)
    labelled_rows = np.array([index_of[q["item_id"]] for q in train])
    models = {}
    for level, y in labels.items():
        y = np.array(y)
        classes = np.unique(y)
        rclf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=6, tol=None, random_state=SEED, n_jobs=4)
        rclf.fit(Xr, y)
        # Product classifier: full fit for unlabelled products, OOF for labelled ones.
        pclf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=6, tol=None, random_state=SEED, n_jobs=4)
        pclf.fit(Xp_all[labelled_rows], y)
        P = np.zeros((len(catalog), len(classes)), dtype=np.float32)
        P[:] = align(pclf.predict_proba(Xp_all), pclf.classes_, classes)
        for tr, te in KFold(5, shuffle=True, random_state=SEED).split(labelled_rows):
            f = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=6, tol=None, random_state=SEED, n_jobs=4)
            f.fit(Xp_all[labelled_rows[tr]], y[tr])
            P[labelled_rows[te]] = align(f.predict_proba(Xp_all[labelled_rows[te]]), f.classes_, classes)
        models[level] = (rv, rclf, classes, P)
        print(f"category level {level}: {len(classes)} classes", file=sys.stderr, flush=True)
    return models


def align(proba, have, want):
    out = np.zeros((proba.shape[0], len(want)), dtype=np.float32)
    pos = {c: i for i, c in enumerate(want)}
    for j, c in enumerate(have):
        out[:, pos[c]] = proba[:, j]
    return out


def main(a):
    gold = json.load(open(a.data_dir / "train_gold.json", encoding="utf-8"))
    catalog = json.load(open(a.data_dir / "catalog.json", encoding="utf-8"))
    index_of = {it["item_id"]: i for i, it in enumerate(catalog)}
    val_ids = set(json.load(open(a.split)))
    train_ids = {q["query_id"] for q in gold} - val_ids
    if a.queries:
        queries = json.load(open(a.queries, encoding="utf-8"))
    else:
        queries = [q for q in gold if q["query_id"] in val_ids]
    dense, bm25 = load_rankings(a.dense), load_rankings(a.bm25)
    rrf = load_rankings(a.rrf) if a.rrf else {
        qid: fuse(dense[qid], bm25[qid], a.k, a.dense_weight) for qid in dense}

    print("building field indexes", file=sys.stderr, flush=True)
    full_docs = [tokens(" ".join(it.get(f) or "" for f in FIELDS)) for it in catalog]
    full = FieldBM25(full_docs)
    title = FieldBM25([tokens(it.get("title")) for it in catalog])
    title_sets = [set(tokens(it.get("title"))) for it in catalog]
    stores = [" ".join(tokens(it.get("store"))) for it in catalog]
    prod_text = [" ".join(it.get(f) or "" for f in ("title", "features", "description")) for it in catalog]
    cats = category_models(gold, train_ids, catalog, index_of)
    ce = None
    if a.ce_scores:
        ce = {r["query_id"]: dict(zip(r["item_ids"], r["scores"]))
              for r in map(json.loads, open(a.ce_scores, encoding="utf-8"))}

    X, y, groups, qids, cands = [], [], [], [], []
    for n, q in enumerate(queries, 1):
        qid = q["query_id"]
        texts = [r["text"] for r in q["reviews"]]
        joined = "\n".join(texts)
        qc = Counter(tokens(joined))
        per_review = [Counter(tokens(t)) for t in texts]
        rtok = set(qc)
        rjoined = " " + " ".join(tokens(joined)) + " "
        rids = model_ids(joined)
        rspec = specs(joined)
        cat_q = {lvl: align(m[1].predict_proba(m[0].transform([joined])), m[1].classes_, m[2])[0]
                 for lvl, m in cats.items()}
        dr = {it: i + 1 for i, it in enumerate(dense[qid])}
        br = {it: i + 1 for i, it in enumerate(bm25[qid])}
        cand = rrf[qid][: a.depth]
        rows = []
        for rank, it in enumerate(cand, 1):
            i = index_of[it]
            d, b = dr.get(it, 400), br.get(it, 400)
            bs = full.score(qc, i)
            rb = [full.score(c, i) for c in per_review]
            tset = title_sets[i]
            tidf = sum(title.idf.get(t, 0) for t in tset) or 1.0
            cover = sum(title.idf.get(t, 0) for t in tset if t in rtok) / tidf
            hit_title = sum(1 for c in per_review if any(t in c for t in tset if title.idf.get(t, 0) > 3))
            rows.append([
                rank, d, b, a.dense_weight / (a.k + d) + 1 / (a.k + b), math.log(d), math.log(b),
                float(it in dr), float(it in br), bs, 0.0, title.score(qc, i),
                max(rb), sum(rb) / 5, hit_title,
                cover, float(bool(stores[i]) and f" {stores[i]} " in rjoined),
                float(bool(rids & model_ids(prod_text[i]))), float(bool(rspec & specs(prod_text[i]))),
                float(cat_q["leaf"] @ cats["leaf"][3][i]), float(cat_q["top"] @ cats["top"][3][i]),
                float(cat_q["mid"] @ cats["mid"][3][i]), math.log1p(len(full_docs[i])),
                float(bool(catalog[i].get("description"))),
            ])
        top = max(r[8] for r in rows) or 1.0
        for r in rows:
            r[9] = r[8] / top
        if ce is not None:
            qs = ce[qid]
            vals = [qs.get(it, min(qs.values())) for it in cand]
            best = max(vals)
            order = {j: r + 1 for r, j in enumerate(sorted(range(len(vals)), key=lambda j: -vals[j]))}
            for j, r in enumerate(rows):
                r.extend([vals[j], vals[j] - best, math.log(order[j])])
        X.extend(rows)
        target = q.get("item_id")
        y.extend(int(it == target) for it in cand)
        groups.append(len(cand))
        qids.append(qid)
        cands.append(cand)
        if n % 200 == 0:
            print(f"features {n}/{len(queries)}", file=sys.stderr, flush=True)
    np.savez_compressed(a.out, X=np.array(X, dtype=np.float32), y=np.array(y, dtype=np.int8),
                        groups=np.array(groups), qids=np.array(qids), cands=np.array(cands),
                        names=np.array(FEATURE_NAMES + (["ce_score", "ce_gap", "log_ce_rank"] if ce else [])))
    print(f"saved {a.out}", file=sys.stderr)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--queries", type=Path, help="Query file (default: validation split of train_gold)")
    p.add_argument("--dense", type=Path, required=True)
    p.add_argument("--bm25", type=Path, required=True)
    p.add_argument("--rrf", type=Path, help="Saved RRF top-200 (default: fuse --dense and --bm25)")
    p.add_argument("--depth", type=int, default=100)
    p.add_argument("--k", type=float, default=15)
    p.add_argument("--dense-weight", type=float, default=1.75)
    p.add_argument("--ce-scores", type=Path, help="Cross-encoder scores JSONL from train_cross_encoder_v2.py score")
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
