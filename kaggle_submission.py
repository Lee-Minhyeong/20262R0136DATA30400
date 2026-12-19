"""Model-independent, local Kaggle submission writer.

predict(query) must return exactly ten distinct catalog item IDs in rank order.
It receives the full query so models may use reviews individually or together.
"""
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

TOP_K = 10
FIELDS = ["query_id"] + [f"item_id_{i}" for i in range(1, TOP_K + 1)]


def load_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def validate_submission(path, query_ids, catalog_ids):
    catalog_ids = set(catalog_ids)
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Duplicate query IDs")
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise ValueError("Invalid CSV header")
        count = 0
        for count, row in enumerate(reader, start=1):
            if count > len(query_ids) or row["query_id"] != query_ids[count - 1]:
                raise ValueError("Query order or row count mismatch")
            predicted = [row[field] for field in FIELDS[1:]]
            if set(row) != set(FIELDS) or len(set(predicted)) != TOP_K:
                raise ValueError("Invalid columns or duplicate predictions")
            if not all(item_id in catalog_ids for item_id in predicted):
                raise ValueError("Prediction absent from catalog")
        if count != len(query_ids):
            raise ValueError("Row count mismatch")
    return count



def write_submission(queries, catalog_ids, predict, output, progress_every=500):
    """Write and validate predictions; preserve existing output on any failure.

    No sorting, deduplication or padding is applied to model predictions.
    Only aggregate progress is printed, never review text or model outputs.
    """
    queries = list(queries)
    catalog_ids = list(catalog_ids)
    query_ids = [query["query_id"] for query in queries]
    if not queries or len(set(query_ids)) != len(query_ids):
        raise ValueError("Queries must be nonempty with unique query IDs")
    if not all(isinstance(qid, str) and qid for qid in query_ids):
        raise ValueError("Query IDs must be nonempty strings")
    if len(set(catalog_ids)) != len(catalog_ids):
        raise ValueError("Duplicate catalog IDs")
    catalog_set = set(catalog_ids)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                dir=output.parent, prefix=output.name + ".",
                                suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.writer(handle)
            writer.writerow(FIELDS)
            for index, query in enumerate(queries, start=1):
                result = predict(query)
                if isinstance(result, (str, bytes)):
                    raise ValueError(f"Row {index}: predict must return an iterable of IDs")
                ranked = list(result)
                if len(ranked) != TOP_K or not all(isinstance(x, str) for x in ranked):
                    raise ValueError(f"Row {index}: require exactly 10 string item IDs")
                if len(set(ranked)) != TOP_K or not set(ranked) <= catalog_set:
                    raise ValueError(f"Row {index}: duplicate or unknown item IDs")
                writer.writerow([query["query_id"]] + ranked)
                if progress_every and (index % progress_every == 0 or index == len(queries)):
                    print(f"Predicted {index:,}/{len(queries):,} queries", flush=True)
        count = validate_submission(temporary, query_ids, catalog_ids)
        temporary.replace(output)
        print(f"Saved and validated {count:,} predictions: {output}", flush=True)
        return output
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
