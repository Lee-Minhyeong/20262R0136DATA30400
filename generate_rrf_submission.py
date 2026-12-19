"""Generate the test submission for A + BM25 RRF at k=60 and weights 2:1."""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from bm25_baseline import BM25, tokenize
from evaluate_rrf import fuse, load_rankings
from kaggle_submission import TOP_K, load_json, write_submission


def write_rankings(path, queries, rankings):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            for index, query in enumerate(queries, start=1):
                row = {"query_id": query["query_id"], "item_ids": next(rankings)}
                handle.write(json.dumps(row) + "\n")
                if index % 1000 == 0 or index == len(queries):
                    print(f"Ranked {index:,}/{len(queries):,} queries", flush=True)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Saved ranked candidates: {path}", flush=True)


def bm25_rankings(model, queries, top_k=50):
    import numpy as np

    # Each posting contains distinct indices, so the updates can run in NumPy.
    postings = {token: (np.asarray(indices), np.asarray(weights))
                for token, (indices, weights) in model.postings.items()}
    scores = np.zeros(len(model.item_ids), dtype=np.float64)
    for query in queries:
        scores.fill(0)
        text = "\n".join(review["text"] for review in query["reviews"])
        for token, frequency in Counter(tokenize(text)).items():
            if token in postings:
                indices, weights = postings[token]
                scores[indices] += frequency * weights
        # Stable sort preserves catalog order for ties, including zero scores.
        yield [model.item_ids[index] for index in np.argsort(-scores, kind="stable")[:top_k]]


def generate(args):
    catalog = load_json(args.data_dir / "catalog.json")
    queries = load_json(args.data_dir / "test_queries.json")
    item_ids = [item["item_id"] for item in catalog]
    query_ids = {query["query_id"] for query in queries}
    if len(item_ids) != 50_000 or len(set(item_ids)) != len(item_ids):
        raise ValueError("Expected 50,000 distinct catalog items")
    if len(queries) != 19_858 or len(query_ids) != len(queries):
        raise ValueError("Expected 19,858 unique test queries")

    catalog_ids = set(item_ids)
    if not args.bm25_only:
        ltr = load_rankings(args.ltr, query_ids, catalog_ids)
    if args.bm25_only or not args.bm25.is_file():
        print("Building BM25 index", flush=True)
        model = BM25(catalog, k1=1.5, b=0.75)
        write_rankings(args.bm25, queries, bm25_rankings(model, queries))
    bm25 = load_rankings(args.bm25, query_ids, catalog_ids)
    if args.bm25_only:
        return

    def predict(query):
        query_id = query["query_id"]
        return fuse(ltr[query_id], bm25[query_id], rank_constant=60, ltr_weight=2.0)[:TOP_K]

    write_submission(queries, item_ids, predict, args.submission)


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    output_dir = directory / "rrf_submission"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=directory)
    parser.add_argument("--bm25", type=Path, default=output_dir / "bm25_test_top50.jsonl")
    parser.add_argument("--ltr", type=Path, default=output_dir / "ltr_test_top50.jsonl")
    parser.add_argument("--submission", type=Path, default=output_dir / "2022320078_final.csv")
    parser.add_argument("--bm25-only", action="store_true")
    generate(parser.parse_args())
