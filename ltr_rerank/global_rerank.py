"""Soft one-to-one re-ranking across queries (Sinkhorn).

Assumption (from train_gold: 20,000 queries, 20,000 distinct items): within a split, each
product is the answer of at most one instance. If many test queries put the same item at
the top, at most one of them can be right, so the item's probability mass is shared out
across queries and each query re-ranks its own list.
"""
import numpy as np


def sinkhorn_rerank(lists, scores, temp=1.0, iters=20, top=50):
    """lists/scores: {qid: [items]}, {qid: [fused scores]} (higher = better)."""
    qids = list(lists)
    items, rows, cols, vals = {}, [], [], []
    for r, q in enumerate(qids):
        s = np.array(scores[q][:top], dtype=float)
        z = (s - s.mean()) / (s.std() or 1.0)
        p = np.exp((z - z.max()) / temp)
        p /= p.sum()
        for it, v in zip(lists[q][:top], p):
            rows.append(r); cols.append(items.setdefault(it, len(items))); vals.append(v)
    rows, cols, vals = np.array(rows), np.array(cols), np.array(vals)
    P = vals.copy()
    for _ in range(iters):
        colsum = np.bincount(cols, weights=P, minlength=len(items))
        P = P / np.maximum(colsum[cols], 1.0)          # each item: total mass <= 1
        rowsum = np.bincount(rows, weights=P, minlength=len(qids))
        P = P / rowsum[rows]                             # each query: mass = 1
    out, start = {}, 0
    for r, q in enumerate(qids):
        n = min(top, len(lists[q]))
        seg = P[start:start + n]
        order = np.argsort(-seg, kind="stable")
        out[q] = [lists[q][i] for i in order] + lists[q][n:]
        start += n
    return out
