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


def review_text(query):
    reviews = query["reviews"]
    if len(reviews) != 5:
        raise ValueError("Each query must contain exactly five reviews")
    return "\n".join(review["text"] for review in reviews)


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


def search(queries, item_ids, vectors, encode_batch, batch_size, top_k):
    for start in range(0, len(queries), batch_size):
        batch = queries[start:start + batch_size]
        texts = [review_text(query) for query in batch]
        embeddings = encode_batch(texts)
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
    split_path = args.output_dir / "validation_query_ids.json"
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
    retrieve = partial(search, queries, item_ids, vectors, encode_batch, args.batch_size)
    if args.mode == "test":
        predictions = dict(zip((q["query_id"] for q in queries), retrieve(TOP_K)))
        write_submission(queries, item_ids, lambda q: predictions[q["query_id"]], args.submission)
        return

    start = time.perf_counter()
    hits_at_10 = hits_at_50 = 0
    prefix = "dense" if args.checkpoint is None else f"ltr_{args.checkpoint.name}"
    candidates_path = args.output_dir / f"{prefix}_{args.mode}_top50.jsonl"
    with candidates_path.open("w", encoding="utf-8") as handle:
        for query, ranked in zip(queries, retrieve(50)):
            hits_at_10 += query["item_id"] in ranked[:10]
            hits_at_50 += query["item_id"] in ranked
            handle.write(json.dumps({"query_id": query["query_id"], "item_ids": ranked}) + "\n")
    search_seconds = time.perf_counter() - start
    token_ids = tokenizer([review_text(query) for query in queries],
                          truncation=False, verbose=False)["input_ids"]
    metrics = {
        "model": MODEL,
        "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "pooling": "attention_masked_mean",
        "similarity": "cosine",
        "queries": len(queries),
        "recall_at_10": hits_at_10 / len(queries),
        "recall_at_50": hits_at_50 / len(queries),
        "search_seconds": round(search_seconds, 2),
        "max_input_tokens": MAX_INPUT_TOKENS,
        "queries_over_token_limit": sum(len(tokens) > MAX_INPUT_TOKENS for tokens in token_ids),
    }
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
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.submission is None:
        folder = "ltr_submission" if args.checkpoint is not None else "dense_submission"
        args.submission = directory / folder / "2022320078_final.csv"
    main(args)
