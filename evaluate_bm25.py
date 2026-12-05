"""Create the shared validation split and evaluate BM25 locally."""

import argparse
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

from bm25_baseline import BM25
from kaggle_submission import load_json


SEED = 42
VALIDATION_SIZE = 2_000


def validation_queries(gold, split_path):
    """Reuse the saved IDs once created, including their evaluation order."""
    by_id = {query["query_id"]: query for query in gold}
    if len(gold) != 20_000 or len(by_id) != len(gold):
        raise ValueError("Expected 20,000 unique labeled queries")
    if split_path.exists():
        ids = load_json(split_path)
    else:
        ids = sorted(random.Random(SEED).sample(sorted(by_id), VALIDATION_SIZE))
        with split_path.open("x", encoding="utf-8") as handle:
            json.dump(ids, handle, indent=2)
            handle.write("\n")
    if len(ids) != VALIDATION_SIZE or len(set(ids)) != VALIDATION_SIZE or not set(ids) <= by_id.keys():
        raise ValueError("Invalid saved validation query IDs")
    return [by_id[query_id] for query_id in ids]


def evaluate(data_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    queries = validation_queries(
        load_json(data_dir / "train_gold.json"),
        output_dir / "validation_query_ids.json",
    )
    catalog = load_json(data_dir / "catalog.json")
    if len(catalog) != 50_000:
        raise ValueError("Expected 50,000 catalog items")
    print(f"Building BM25 index for {len(catalog):,} catalog items", flush=True)
    model = BM25(catalog, k1=1.5, b=0.75)
    if not {query["item_id"] for query in queries} <= set(model.item_ids):
        raise ValueError("A validation target is absent from the catalog")

    hits_at_10 = hits_at_50 = 0
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output_dir, suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            for index, query in enumerate(queries, start=1):
                candidates = model.search(query["reviews"], top_k=50)
                target = query["item_id"]
                hits_at_10 += target in candidates[:10]
                hits_at_50 += target in candidates
                row = {"query_id": query["query_id"], "item_ids": candidates}
                handle.write(json.dumps(row) + "\n")
                if index % 100 == 0:
                    print(f"Evaluated {index:,}/{len(queries):,} queries", flush=True)
            handle.close()
            temporary.replace(output_dir / "bm25_top50.jsonl")
        finally:
            handle.close()
            temporary.unlink(missing_ok=True)

    metrics = {
        "validation_queries": len(queries),
        "catalog_items": len(catalog),
        "k1": 1.5,
        "b": 0.75,
        "hits_at_10": hits_at_10,
        "hits_at_50": hits_at_50,
        "recall_at_10": hits_at_10 / len(queries),
        "recall_at_50": hits_at_50 / len(queries),
    }
    result = json.dumps(metrics, indent=2)
    (output_dir / "bm25_metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result, flush=True)


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=project_dir)
    parser.add_argument("--output-dir", type=Path, default=project_dir / "validation_outputs")
    args = parser.parse_args()
    evaluate(args.data_dir, args.output_dir)
