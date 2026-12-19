"""Append rank features from a second dense ranking (e.g. the hard-negative retriever)
to an existing feature file. Candidates are unchanged."""
import json, math, sys, numpy as np
src, rank_path, out = sys.argv[1:4]
d = dict(np.load(src))
R = {r["query_id"]: {it: i + 1 for i, it in enumerate(r["item_ids"])} for r in map(json.loads, open(rank_path))}
rows = []
for qid, cand, g in zip(d["qids"], d["cands"], d["groups"]):
    rk = R[str(qid)]
    for it in cand[:g]:
        r = rk.get(str(it), 400)
        rows.append([r, math.log(r), float(str(it) in rk), 1.0 / (15 + r)])
d["X"] = np.hstack([d["X"], np.array(rows, dtype=np.float32)])
d["names"] = np.array(list(d["names"]) + ["dense2_rank", "log_dense2_rank", "in_dense2", "dense2_rrf"])
np.savez_compressed(out, **d)
print("saved", out, d["X"].shape)
