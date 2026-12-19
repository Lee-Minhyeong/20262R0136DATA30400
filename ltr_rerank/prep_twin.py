"""CPU preparation for the review-to-review cross-encoder (twin model).

Each training query's five reviews are split at random into an anchor half A (2-3 reviews)
and a twin half B (the rest); A and B describe the same product, so (A, B) is a positive pair.
Writes three files to --out:
  twin_train.jsonl  anchor review indices + 30 hard-negative training queries (TF-IDF on halves)
  twin_val.jsonl    proxy check for the 2,000 validation queries: anchor half vs. B halves of
                    all 20,000 train_gold queries (top-50 TF-IDF candidates, self included if found)
  twin_test.jsonl   each test query vs. the 20,000 train_gold queries (top-50 TF-IDF candidates)
Similarity = mean of word and char_wb(3-5) TF-IDF cosine. Review text stays local.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

SEED = 42


def join(reviews, idx):
    return " ".join(reviews[i]["text"] for i in idx)


def top_k(vecs, banks, texts, k, exclude=None):
    out = []
    for s in range(0, len(texts), 1000):
        S = sum((v.transform(texts[s:s + 1000]) @ b.T).toarray() for v, b in zip(vecs, banks)) / 2
        if exclude is not None:
            for r, j in enumerate(exclude[s:s + 1000]):
                if j is not None:
                    S[r, j] = -1
        out.extend(np.argsort(-S, axis=1)[:, :k].tolist())
        print(f"  {min(s + 1000, len(texts))}/{len(texts)}", flush=True)
    return out


def main(a):
    gold = json.load(open(a.data_dir / "train_gold.json", encoding="utf-8"))
    test = json.load(open(a.data_dir / "test_queries.json", encoding="utf-8"))
    val = set(json.load(open(a.data_dir / "validation_outputs/validation_query_ids.json")))
    rng = np.random.default_rng(SEED)
    split = {}
    for q in gold:
        k = int(rng.integers(2, 4))
        anchor = sorted(rng.choice(5, size=k, replace=False).tolist())
        split[q["query_id"]] = (anchor, [i for i in range(5) if i not in anchor])
    halves_a = [join(q["reviews"], split[q["query_id"]][0]) for q in gold]
    halves_b = [join(q["reviews"], split[q["query_id"]][1]) for q in gold]
    full_gold = [join(q["reviews"], range(5)) for q in gold]
    full_test = [join(q["reviews"], range(5)) for q in test]
    corpus = halves_a + halves_b + full_test
    vecs = [TfidfVectorizer(sublinear_tf=True, min_df=2).fit(corpus),
            TfidfVectorizer(sublinear_tf=True, min_df=2, analyzer="char_wb", ngram_range=(3, 5),
                            max_features=1_000_000).fit(corpus)]
    ids = [q["query_id"] for q in gold]
    a.out.mkdir(parents=True, exist_ok=True)

    print("halves: anchor vs. twin halves", flush=True)
    bank_b = [v.transform(halves_b) for v in vecs]
    rows = list(range(len(gold)))
    neighbours = top_k(vecs, bank_b, halves_a, 50, exclude=None)
    with open(a.out / "twin_train.jsonl", "w") as tr, open(a.out / "twin_val.jsonl", "w") as va:
        hits = []
        for i in rows:
            qid = ids[i]
            if qid in val:
                cands = [ids[j] for j in neighbours[i]]
                hits.append(qid in cands[:10])
                va.write(json.dumps({"query_id": qid, "anchor": split[qid][0], "candidates": cands}) + "\n")
            else:
                negs = [ids[j] for j in neighbours[i] if j != i][:30]
                tr.write(json.dumps({"query_id": qid, "anchor": split[qid][0], "negatives": negs}) + "\n")
        print(f"TF-IDF proxy on validation halves: R@10 {np.mean(hits):.4f}", flush=True)

    print("test: full queries vs. train_gold queries", flush=True)
    bank_full = [v.transform(full_gold) for v in vecs]
    neighbours = top_k(vecs, bank_full, full_test, 50)
    with open(a.out / "twin_test.jsonl", "w") as te:
        for q, nb in zip(test, neighbours):
            te.write(json.dumps({"query_id": q["query_id"], "candidates": [ids[j] for j in nb]}) + "\n")
    json.dump({qid: v[1] for qid, v in split.items()}, open(a.out / "twin_halves.json", "w"))
    print("done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
