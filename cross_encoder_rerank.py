"""Train and evaluate a BERT cross-encoder on dense and BM25 hard negatives."""

import argparse
from collections import Counter
from contextlib import nullcontext
from functools import partial
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time

from bm25_baseline import BM25
from dense_baseline import catalog_vectors, encode, product_text, review_text, search
from evaluate_bm25 import SEED, validation_queries
from evaluate_rrf import fuse, load_rankings
from generate_rrf_submission import bm25_rankings
from kaggle_submission import load_json


def hard_negatives(target, dense, lexical, count, rng, item_ids):
    selected = []
    for left, right in zip(dense, lexical):
        for item in (left, right):
            if item != target and item not in selected:
                selected.append(item)
                if len(selected) == count:
                    return selected
    available = [item for item in item_ids if item != target and item not in selected]
    return selected + rng.sample(available, count - len(selected))


def pair_batch(tokenizer, reviews, products, device):
    # Leave space for product metadata and the three BERT pair separators.
    query_ids = tokenizer(reviews, add_special_tokens=False, truncation=True, max_length=253)["input_ids"]
    product_ids = tokenizer(products, add_special_tokens=False, truncation=True, max_length=128)["input_ids"]
    features = []
    for query, product in zip(query_ids, product_ids):
        features.append({
            "input_ids": [tokenizer.cls_token_id, *query, tokenizer.sep_token_id,
                          *product, tokenizer.sep_token_id],
            "token_type_ids": [0] * (len(query) + 2) + [1] * (len(product) + 1),
        })
    return tokenizer.pad(features, padding=True, return_attention_mask=True,
                         return_tensors="pt").to(device)


def train(args, queries, catalog, products, device):
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    if args.checkpoint.exists():
        raise FileExistsError(f"Checkpoint already exists: {args.checkpoint}")
    item_ids = list(products)
    source = str(args.dense_checkpoint.resolve())
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModel.from_pretrained(source, local_files_only=True,
                                     use_safetensors=True).to(device).eval()
    encode_batch = partial(encode, tokenizer=tokenizer, model=model, device=device)
    vectors = catalog_vectors(args.data_dir / "catalog.json", catalog, encode_batch, model,
                              device, args.score_batch_size, args.output_dir, args.dense_checkpoint)
    print("Mining A and BM25 negatives from the training split", flush=True)
    dense = list(search(queries, item_ids, vectors, encode_batch, args.score_batch_size, 20))
    del vectors, encode_batch, model
    lexical = bm25_rankings(BM25(catalog), queries)
    rng = random.Random(SEED)
    training = []
    for i, (query, dense_rank, bm25_rank) in enumerate(zip(queries, dense, lexical), start=1):
        target = query["item_id"]
        negatives = hard_negatives(target, dense_rank, bm25_rank, args.negatives, rng, item_ids)
        training.append((review_text(query), [target, *negatives]))
        if i % 1000 == 0 or i == len(queries):
            print(f"Mined {i:,}/{len(queries):,} training queries", flush=True)
    rng.shuffle(training)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, local_files_only=True, use_safetensors=True, num_labels=1
    ).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    mixed = device.type == "cuda" and torch.cuda.is_bf16_supported()
    step_count = (len(training) + args.query_batch_size - 1) // args.query_batch_size
    for step, start in enumerate(range(0, len(training), args.query_batch_size), start=1):
        batch = training[start:start + args.query_batch_size]
        reviews = [text for text, ids in batch for _ in ids]
        texts = [products[item] for _, ids in batch for item in ids]
        inputs = pair_batch(tokenizer, reviews, texts, device)
        optimizer.zero_grad(set_to_none=True)
        with (torch.autocast("cuda", dtype=torch.bfloat16) if mixed else nullcontext()):
            scores = model(**inputs).logits.reshape(len(batch), args.negatives + 1)
        labels = torch.zeros(len(batch), dtype=torch.long, device=device)
        loss = torch.nn.functional.cross_entropy(scores.float(), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0 or step == step_count:
            print(f"Epoch 1: {step:,}/{step_count:,} steps; batch loss {loss.item():.4f}", flush=True)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.checkpoint.parent) as temporary:
        staging = Path(temporary) / "epoch_1"
        model.save_pretrained(staging, safe_serialization=True)
        tokenizer.save_pretrained(staging)
        staging.rename(args.checkpoint.resolve())
    print(f"Saved checkpoint: {args.checkpoint}", flush=True)


def deep_rankings(path, queries, products):
    query_ids = {query["query_id"] for query in queries}
    rankings = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            query_id, items = row["query_id"], row["item_ids"]
            if query_id in rankings or len(items) != 200 or len(set(items)) != 200:
                raise ValueError(f"Expected one top-200 ranking per query: {query_id}")
            if not set(items) <= products.keys():
                raise ValueError(f"Unknown candidate product for {query_id}")
            rankings[query_id] = items
    if rankings.keys() != query_ids:
        raise ValueError("A top-200 file does not match the fixed validation queries")
    return rankings


def evaluate(args, queries, products, device):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dense = deep_rankings(args.dense_rankings, queries, products)
    lexical = load_rankings(args.bm25_rankings, {q["query_id"] for q in queries}, products.keys())
    if args.mode == "pilot":
        queries = queries[:200]
    source = str(args.checkpoint.resolve())
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, local_files_only=True, use_safetensors=True
    ).to(device).eval()
    hits = Counter()
    changes = Counter()
    rows = []
    start = time.perf_counter()
    with torch.inference_mode():
        for i, query in enumerate(queries, start=1):
            query_id, target = query["query_id"], query["item_id"]
            a, b = dense[query_id], lexical[query_id]
            shallow = set(a[:50]) | set(b)
            candidates = list(dict.fromkeys(a[:100] + b))
            review = review_text(query)
            scores = []
            for offset in range(0, len(candidates), args.score_batch_size):
                batch = candidates[offset:offset + args.score_batch_size]
                inputs = pair_batch(tokenizer, [review] * len(batch),
                                    [products[item] for item in batch], device)
                scores.extend(model(**inputs).logits.squeeze(-1).tolist())
            ordered = sorted(zip(candidates, scores), key=lambda pair: -pair[1])
            wide_top10 = [item for item, _ in ordered[:10]]
            shallow_top10 = [item for item, _ in ordered if item in shallow][:10]
            rrf_hit = target in fuse(a[:50], b, 60, 2.0)[:10]
            hits["rrf_2_to_1"] += rrf_hit
            for key, ranked, pool in (("a50_plus_bm25", shallow_top10, shallow),
                                      ("a100_plus_bm25", wide_top10, candidates)):
                hit = target in ranked
                hits[key] += hit
                hits[f"{key}_candidate_coverage"] += target in pool
                changes[f"{key}_added"] += hit and not rrf_hit
                changes[f"{key}_lost"] += rrf_hit and not hit
            rows.append({"query_id": query_id, "a50_plus_bm25": shallow_top10,
                         "a100_plus_bm25": wide_top10})
            if i % 50 == 0 or i == len(queries):
                print(f"Reranked {i:,}/{len(queries):,} queries", flush=True)
    result = {
        "queries": len(queries),
        "recall": {key: hits[key] / len(queries) for key in hits},
        "changes_vs_rrf": dict(changes),
        "seconds": round(time.perf_counter() - start, 2),
    }
    stem = args.output_dir / f"cross_encoder_{args.mode}"
    with stem.with_name(stem.name + "_top10.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    serialized = json.dumps(result, indent=2)
    stem.with_name(stem.name + "_metrics.json").write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


def main(args):
    import torch

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if not args.split.is_file():
        raise FileNotFoundError(f"Missing fixed validation manifest: {args.split}")
    device = torch.device(args.device)
    gold = load_json(args.data_dir / "train_gold.json")
    validation = validation_queries(gold, args.split)
    catalog = load_json(args.data_dir / "catalog.json")
    products = {item["item_id"]: product_text(item) for item in catalog}
    if len(catalog) != 50_000 or len(products) != len(catalog):
        raise ValueError("Expected 50,000 unique catalog products")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "train":
        held_out = {query["query_id"] for query in validation}
        train(args, [q for q in gold if q["query_id"] not in held_out], catalog, products, device)
    else:
        evaluate(args, validation, products, device)


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    output = directory / "validation_outputs"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "pilot", "validation"))
    parser.add_argument("--data-dir", type=Path, default=directory)
    parser.add_argument("--output-dir", type=Path, default=output)
    parser.add_argument("--split", type=Path, default=output / "validation_query_ids.json")
    parser.add_argument("--dense-checkpoint", type=Path, default=directory / "ltr_checkpoints" / "epoch_1")
    parser.add_argument("--checkpoint", type=Path, default=directory / "cross_encoder_checkpoints" / "epoch_1")
    parser.add_argument("--dense-rankings", type=Path, default=output / "ltr_epoch_1_deep_validation_top200.jsonl")
    parser.add_argument("--bm25-rankings", type=Path, default=output / "bm25_top50.jsonl")
    parser.add_argument("--negatives", type=int, default=4)
    parser.add_argument("--query-batch-size", type=int, default=4)
    parser.add_argument("--score-batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if not 1 <= args.negatives <= 20 or min(args.query_batch_size, args.score_batch_size) < 1:
        parser.error("Use 1–20 negatives and positive batch sizes")
    main(args)
