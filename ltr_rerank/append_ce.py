"""Append cross-encoder features to an existing feature file (same formula as ltr_features.py --ce-scores)."""
import json, math, sys, numpy as np
src, ce_path, out = sys.argv[1:4]
d = dict(np.load(src))
ce = {r["query_id"]: dict(zip(r["item_ids"], r["scores"])) for r in map(json.loads, open(ce_path))}
rows, s = [], 0
for qid, cand, g in zip(d["qids"], d["cands"], d["groups"]):
    qs = ce[str(qid)]; lo = min(qs.values())
    vals = [qs.get(str(it), lo) for it in cand[:g]]
    best = max(vals)
    order = {j: r + 1 for r, j in enumerate(sorted(range(len(vals)), key=lambda j: -vals[j]))}
    rows += [[v, v - best, math.log(order[j])] for j, v in enumerate(vals)]
    s += g
d["X"] = np.hstack([d["X"], np.array(rows, dtype=np.float32)])
d["names"] = np.array(list(d["names"]) + ["ce_score", "ce_gap", "log_ce_rank"])
np.savez_compressed(out, **d)
print("saved", out, d["X"].shape)
