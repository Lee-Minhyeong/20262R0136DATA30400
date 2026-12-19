"""Evaluate weighted reciprocal rank fusion on the fixed validation split."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from evaluate_bm25 import validation_queries
from kaggle_submission import load_json


def load_rankings(path, query_ids, catalog_ids, top_k=50):
    rankings = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            query_id, items = row["query_id"], row["item_ids"]
            if query_id in rankings or len(items) != top_k or len(set(items)) != top_k:
                raise ValueError(f"Duplicate query or invalid top {top_k} in {path}: {query_id}")
            if not set(items) <= catalog_ids:
                raise ValueError(f"Unknown catalog item in {path}: {query_id}")
            rankings[query_id] = items
    if rankings.keys() != query_ids:
        raise ValueError(f"Query IDs in {path} do not match the requested queries")
    return rankings


def fuse(ltr, bm25, rank_constant, ltr_weight=1.0):
    scores = Counter()
    for ranking, weight in ((ltr, ltr_weight), (bm25, 1.0)):
        for rank, item in enumerate(ranking, start=1):
            scores[item] += weight / (rank_constant + rank)
    ltr_positions = {item: rank for rank, item in enumerate(ltr)}
    return sorted(scores, key=lambda item: (-scores[item], ltr_positions.get(item, len(ltr)), item))


def evaluate(data_dir, split, bm25_path, ltr_path, output_dir, rank_constant,
             ltr_weight=1.0, top_k=50):
    if not split.is_file():
        raise FileNotFoundError(f"Missing fixed validation manifest: {split}")
    queries = validation_queries(load_json(data_dir / "train_gold.json"), split)
    query_ids = {query["query_id"] for query in queries}
    catalog_ids = {item["item_id"] for item in load_json(data_dir / "catalog.json")}
    bm25 = load_rankings(bm25_path, query_ids, catalog_ids, top_k)
    ltr = load_rankings(ltr_path, query_ids, catalog_ids, top_k)
    cutoffs = (10, 50, 100, 200) if top_k == 200 else (10, 50)
    hits = {method: Counter() for method in ("bm25", "ltr", "rrf")}
    added = lost = union_hits = 0
    rows = []
    for query in queries:
        query_id, target = query["query_id"], query["item_id"]
        merged = fuse(ltr[query_id], bm25[query_id], rank_constant, ltr_weight)
        for method, ranked in (("bm25", bm25[query_id]), ("ltr", ltr[query_id]), ("rrf", merged)):
            for cutoff in cutoffs:
                hits[method][cutoff] += target in ranked[:cutoff]
        old_hit = target in ltr[query_id][:10]
        new_hit = target in merged[:10]
        added += new_hit and not old_hit
        lost += old_hit and not new_hit
        union_hits += target in merged
        rows.append({"query_id": query_id, "item_ids": merged[:top_k]})
    count = len(queries)
    results = {
        "queries": count,
        "rank_constant": rank_constant,
        "ltr_weight": ltr_weight,
        "bm25_weight": 1.0,
        "models": {
            method: {f"recall_at_{k}": model_hits[k] / count for k in cutoffs}
            for method, model_hits in hits.items()
        },
        "recall_in_candidate_union": union_hits / count,
        "added_top10_hits_vs_ltr": added,
        "lost_top10_hits_vs_ltr": lost,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    weight_suffix = "" if ltr_weight == 1.0 else f"_ltr{ltr_weight}"
    depth_suffix = "_depth200" if top_k == 200 else ""
    stem = f"rrf_k{rank_constant}{weight_suffix}{depth_suffix}_validation"
    with (output_dir / f"{stem}_top{top_k}.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    result = json.dumps(results, indent=2)
    (output_dir / f"{stem}_metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    validation_dir = project_dir / "validation_outputs"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=project_dir)
    parser.add_argument("--split", type=Path, default=validation_dir / "validation_query_ids.json")
    parser.add_argument("--bm25", type=Path, default=validation_dir / "bm25_top50.jsonl")
    parser.add_argument("--ltr", type=Path, default=validation_dir / "ltr_epoch_1_validation_top50.jsonl")
    parser.add_argument("--output-dir", type=Path, default=validation_dir)
    parser.add_argument("--rank-constant", type=int, default=60)
    parser.add_argument("--top-k", type=int, choices=(50, 200), default=50,
                        help="Expected candidate count per input ranking")
    parser.add_argument("--ltr-weight", type=float, default=1.0,
                        help="Weight for BERT LTR relative to BM25's fixed weight of 1")
    args = parser.parse_args()
    if args.rank_constant < 0:
        parser.error("--rank-constant must be nonnegative")
    if not math.isfinite(args.ltr_weight) or args.ltr_weight <= 0:
        parser.error("--ltr-weight must be positive and finite")
    evaluate(args.data_dir, args.split, args.bm25, args.ltr, args.output_dir,
             args.rank_constant, args.ltr_weight, args.top_k)
