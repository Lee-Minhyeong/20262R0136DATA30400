"""Basic BERT dense retrieval with all five reviews concatenated."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
import time

from evaluate_bm25 import SEED, validation_queries
from kaggle_submission import TOP_K, load_json, write_submission


MODEL = "google-bert/bert-base-uncased"
MAX_INPUT_TOKENS = 512
FIELDS = ("title", "store", "features", "description")


def review_texts(query):
    reviews = query["reviews"]
    if len(reviews) != 5:
        raise ValueError("Each query must contain exactly five reviews")
    return [review["text"] for review in reviews]


def review_text(query):
    return "\n".join(review_texts(query))


def aggregate_reviews(vectors):
    import torch

    return torch.nn.functional.normalize(vectors.reshape(-1, 5, vectors.shape[-1]).mean(dim=1), dim=1)


def product_text(item):
    return "\n".join(item.get(field) or "" for field in FIELDS)


def mean_pool(hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


def embed(inputs, model):
    import torch
    hidden = model(**inputs).last_hidden_state.float()
    return torch.nn.functional.normalize(mean_pool(hidden, inputs["attention_mask"]), dim=1)


def encode(texts, tokenizer, model, device):
    import torch
    inputs = tokenizer(texts, padding=True, truncation=True,
                       max_length=MAX_INPUT_TOKENS, return_tensors="pt").to(device)
    with torch.inference_mode():
        return embed(inputs, model)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def catalog_vectors(catalog_path, catalog, encode_batch, model, device, batch_size, cache_dir,
                    checkpoint=None):
    import numpy as np
    import torch

    fingerprint = file_digest(catalog_path)
    revision = getattr(model.config, "_commit_hash", None) or "default"
    if checkpoint is not None:
        revision = f"ltr_{file_digest(checkpoint / 'model.safetensors')}"
    cache = cache_dir / f"bert_base_uncased_mean_cosine_{MAX_INPUT_TOKENS}_{revision}_{fingerprint}.npy"

    if cache.exists():
        vectors = torch.from_numpy(np.load(cache, allow_pickle=False))
        print(f"Loaded {len(vectors):,} cached product embeddings", flush=True)
    else:
        texts = [product_text(item) for item in catalog]
        vectors = torch.empty((len(catalog), model.config.hidden_size), dtype=torch.float32)
        for start in range(0, len(texts), batch_size):
            end = min(start + batch_size, len(texts))
            vectors[start:end] = encode_batch(texts[start:end]).cpu()
            if start // batch_size % 100 == 0 or end == len(texts):
                print(f"Encoded {end:,}/{len(texts):,} products", flush=True)
        with NamedTemporaryFile(dir=cache_dir, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            with temporary.open("wb") as handle:
                np.save(handle, vectors.numpy(), allow_pickle=False)
            temporary.replace(cache)
        finally:
            temporary.unlink(missing_ok=True)
    if tuple(vectors.shape) != (len(catalog), model.config.hidden_size) or vectors.dtype != torch.float32:
        raise ValueError("Unexpected cached catalog embedding shape or dtype")
    return vectors.to(device)


def search(queries, item_ids, vectors, encode_batch, batch_size, top_k, review_mode="concat"):
    for start in range(0, len(queries), batch_size):
        batch = queries[start:start + batch_size]
        if review_mode == "separate":
            texts = [text for query in batch for text in review_texts(query)]
            embeddings = aggregate_reviews(encode_batch(texts))
        else:
            embeddings = encode_batch([review_text(query) for query in batch])
        indexes = (embeddings @ vectors.T).topk(top_k, dim=1).indices.cpu().tolist()
        for row in indexes:
            yield [item_ids[index] for index in row]


def main(args):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select the SageMaker PyTorch kernel.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_path = args.split or args.output_dir / "validation_query_ids.json"
    if args.checkpoint is not None and args.mode != "test" and not split_path.is_file():
        raise FileNotFoundError(f"Copy the fixed BM25 validation manifest to {split_path}")
    catalog_path = args.data_dir / "catalog.json"
    catalog = load_json(catalog_path)
    item_ids = [item["item_id"] for item in catalog]
    if len(item_ids) != 50_000 or len(set(item_ids)) != len(item_ids):
        raise ValueError("Expected 50,000 unique catalog items")

    if args.mode == "test":
        queries = load_json(args.data_dir / "test_queries.json")
        if len(queries) != 19_858:
            raise ValueError("Expected 19,858 test queries")
    else:
        queries = validation_queries(load_json(args.data_dir / "train_gold.json"),
                                     split_path)
        if args.mode == "pilot":
            queries = queries[:200]

    device = torch.device(args.device)
    source = str(args.checkpoint.resolve()) if args.checkpoint is not None else MODEL
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModel.from_pretrained(source, use_safetensors=True).to(device).eval()
    encode_batch = partial(encode, tokenizer=tokenizer, model=model, device=device)
    print(f"Device: {device}; input limit: {MAX_INPUT_TOKENS} tokens", flush=True)
    start = time.perf_counter()
    vectors = catalog_vectors(catalog_path, catalog, encode_batch, model, device,
                              args.batch_size, args.output_dir, args.checkpoint)
    print(f"Catalog setup: {time.perf_counter() - start:.1f} seconds", flush=True)
    query_batch_size = max(1, args.batch_size // 5) if args.review_mode == "separate" else args.batch_size
    retrieve = partial(search, queries, item_ids, vectors, encode_batch, query_batch_size,
                       review_mode=args.review_mode)
    if args.mode == "test":
        if args.test_top50 is not None:
            from generate_rrf_submission import write_rankings

            write_rankings(args.test_top50, queries, retrieve(50))
            return
        predictions = dict(zip((q["query_id"] for q in queries), retrieve(TOP_K)))
        write_submission(queries, item_ids, lambda q: predictions[q["query_id"]], args.submission)
        return

    cutoffs = (10, 50, 100, 200) if args.deep_recall else (10, 50)
    depth = cutoffs[-1]
    hits = dict.fromkeys(cutoffs, 0)
    prefix = "dense" if args.checkpoint is None else f"ltr_{args.checkpoint.name}"
    if args.review_mode == "separate":
        if args.checkpoint is not None:
            prefix += f"_{file_digest(args.checkpoint / 'model.safetensors')}"
        prefix += "_separate"
    if args.deep_recall:
        prefix += "_deep"
    token_ids = tokenizer([review_text(query) for query in queries],
                          truncation=False, verbose=False)["input_ids"]
    concat_over_limit = [len(tokens) > MAX_INPUT_TOKENS for tokens in token_ids]
    groups = {
        "concat_over_limit": {"queries": 0, "hits_at_10": 0},
        "concat_within_limit": {"queries": 0, "hits_at_10": 0},
    }
    start = time.perf_counter()
    candidates_path = args.output_dir / f"{prefix}_{args.mode}_top{depth}.jsonl"
    with candidates_path.open("w", encoding="utf-8") as handle:
        for query, ranked, over_limit in zip(queries, retrieve(depth), concat_over_limit):
            target = query["item_id"]
            rank = ranked.index(target) + 1 if target in ranked else depth + 1
            for cutoff in cutoffs:
                hits[cutoff] += rank <= cutoff
            group = groups["concat_over_limit" if over_limit else "concat_within_limit"]
            group["queries"] += 1
            group["hits_at_10"] += rank <= TOP_K
            handle.write(json.dumps({"query_id": query["query_id"], "item_ids": ranked}) + "\n")
    search_seconds = time.perf_counter() - start
    for group in groups.values():
        group["recall_at_10"] = group["hits_at_10"] / group["queries"] if group["queries"] else None
    if args.review_mode == "separate":
        review_ids = tokenizer([text for query in queries for text in review_texts(query)],
                               truncation=False, verbose=False)["input_ids"]
        actual_over_limit = sum(
            any(len(ids) > MAX_INPUT_TOKENS for ids in review_ids[start:start + 5])
            for start in range(0, len(review_ids), 5)
        )
    else:
        actual_over_limit = sum(concat_over_limit)
    metrics = {
        "model": MODEL,
        "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "pooling": "attention_masked_mean",
        "review_mode": args.review_mode,
        "similarity": "cosine",
        "queries": len(queries),
        **{f"recall_at_{cutoff}": hits[cutoff] / len(queries) for cutoff in cutoffs},
        "search_seconds": round(search_seconds, 2),
        "max_input_tokens": MAX_INPUT_TOKENS,
        "queries_over_token_limit": actual_over_limit,
        "recall_by_concat_length": groups,
    }
    if args.deep_recall:
        metrics["new_hits_at_ranks_51_to_100"] = hits[100] - hits[50]
        metrics["new_hits_at_ranks_101_to_200"] = hits[200] - hits[100]
    if device.type == "cuda":
        metrics["peak_gpu_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    result = json.dumps(metrics, indent=2)
    (args.output_dir / f"{prefix}_{args.mode}_metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "validation", "test"))
    parser.add_argument("--data-dir", type=Path, default=directory)
    parser.add_argument("--output-dir", type=Path, default=directory / "validation_outputs")
    parser.add_argument("--split", type=Path, help="Fixed validation query manifest")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--review-mode", choices=("concat", "separate"), default="concat")
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--test-top50", type=Path, help="Write test candidates as JSONL instead of CSV")
    parser.add_argument("--deep-recall", action="store_true", help="Also measure Recall@100 and Recall@200")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.test_top50 is not None and args.mode != "test":
        parser.error("--test-top50 requires test mode")
    if args.deep_recall and args.mode == "test":
        parser.error("--deep-recall requires labeled evaluation queries")
    if args.submission is None:
        folder = "ltr_submission" if args.checkpoint is not None else "dense_submission"
        if args.review_mode == "separate":
            folder = Path(folder) / "separate"
        args.submission = directory / folder / "2022320078_final.csv"
    main(args)
