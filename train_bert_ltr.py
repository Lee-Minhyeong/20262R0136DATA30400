"""Fine-tune BERT with binary list-wise loss and in-batch negatives."""

import argparse
from contextlib import nullcontext
from functools import partial
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from dense_baseline import (
    MAX_INPUT_TOKENS, MODEL, aggregate_reviews, catalog_vectors, embed, encode,
    product_text, review_text, review_texts, search,
)
from evaluate_bm25 import SEED, validation_queries
from kaggle_submission import load_json


def training_data(data_dir, split_path):
    if not split_path.is_file():
        raise FileNotFoundError(f"Copy the fixed BM25 validation manifest to {split_path}")
    gold = load_json(data_dir / "train_gold.json")
    held_out = {query["query_id"] for query in validation_queries(gold, split_path)}
    training = [query for query in gold if query["query_id"] not in held_out]
    if len(training) != 18_000 or len({query["item_id"] for query in training}) != len(training):
        raise ValueError("Expected 18,000 training pairs with distinct positive item IDs")
    return training, load_json(data_dir / "catalog.json")


def listwise_loss(queries, products, temperature, hard_negatives=None):
    import torch

    queries = queries.float()
    logits = queries @ products.float().T
    if hard_negatives is not None:
        hard_scores = (queries[:, None, :] * hard_negatives.float()).sum(dim=-1)
        logits = torch.cat((logits, hard_scores), dim=1)
    labels = torch.arange(len(queries), device=queries.device)
    return torch.nn.functional.cross_entropy(logits / temperature, labels)


def mine_hard_negatives(args, queries, catalog, tokenizer, model, device):
    item_ids = [item["item_id"] for item in catalog]
    encode_batch = partial(encode, tokenizer=tokenizer, model=model, device=device)
    args.embedding_cache.mkdir(parents=True, exist_ok=True)
    model.eval()
    vectors = catalog_vectors(args.data_dir / "catalog.json", catalog, encode_batch, model,
                              device, args.batch_size, args.embedding_cache, args.init_checkpoint)
    print("Mining A's top-ranked incorrect products on training queries", flush=True)
    negatives = []
    rankings = search(queries, item_ids, vectors, encode_batch, args.batch_size,
                      args.hard_negatives + 1)
    for index, (query, ranked) in enumerate(zip(queries, rankings), start=1):
        negatives.append([item for item in ranked if item != query["item_id"]][:args.hard_negatives])
        if index % 1000 == 0 or index == len(queries):
            print(f"Mined {index:,}/{len(queries):,} training queries", flush=True)
    return negatives


def train(args):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select the SageMaker PyTorch kernel.")
    device = torch.device(args.device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    paths = [args.checkpoints_dir / f"epoch_{epoch}" for epoch in range(1, args.epochs + 1)]
    for path in paths:
        if path.exists():
            raise FileExistsError(f"{path} already exists. Use a fresh --checkpoints-dir.")
    training, catalog = training_data(args.data_dir, args.split)
    products = {item["item_id"]: product_text(item) for item in catalog}
    prepare_reviews = review_texts if args.review_mode == "separate" else review_text
    args.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    source = str(args.init_checkpoint.resolve()) if args.init_checkpoint is not None else MODEL
    local_only = args.init_checkpoint is not None
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_only)
    model = AutoModel.from_pretrained(source, use_safetensors=True,
                                     local_files_only=local_only).to(device)
    negatives = (mine_hard_negatives(args, training, catalog, tokenizer, model, device)
                 if args.hard_negatives else [[] for _ in training])
    pairs = [(prepare_reviews(query), products[query["item_id"]], [products[item] for item in hard])
             for query, hard in zip(training, negatives)]
    del catalog, products, training, negatives
    model.train()
    if device.type == "cuda" and args.review_mode == "separate":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loader = torch.utils.data.DataLoader(
        pairs, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    print(f"Training pairs: {len(pairs):,}; validation held out: 2,000; device: {device}; "
          f"precision: {'bf16' if use_bf16 else 'fp32'}", flush=True)

    for epoch, checkpoint in enumerate(paths, start=1):
        running_loss = torch.zeros((), device=device)
        steps = 0
        for query_texts, product_texts, negative_columns in loader:
            batch_count = len(product_texts)
            if batch_count < 2:
                continue
            if args.review_mode == "separate":
                query_texts = [text for reviews in zip(*query_texts) for text in reviews]
            negative_texts = [text for row in zip(*negative_columns) for text in row]
            inputs = tokenizer(
                list(query_texts) + list(product_texts) + negative_texts, padding=True, truncation=True,
                max_length=MAX_INPUT_TOKENS, return_tensors="pt",
            ).to(device)
            optimizer.zero_grad(set_to_none=True)
            with (torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()):
                vectors = embed(inputs, model)
            queries, products, hard = vectors.split([len(query_texts), batch_count, len(negative_texts)])
            if args.review_mode == "separate":
                queries = aggregate_reviews(queries)
            hard = hard.reshape(batch_count, args.hard_negatives, vectors.shape[-1])
            loss = listwise_loss(queries, products, args.temperature,
                                 hard if args.hard_negatives else None)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            running_loss += loss.detach()
            steps += 1
            if steps % 100 == 0:
                print(f"Epoch {epoch}: {steps:,}/{len(loader):,} steps; "
                      f"mean loss {running_loss.item() / steps:.4f}", flush=True)
        metrics = {
            "base_model": MODEL,
            "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
            "hard_negatives_per_query": args.hard_negatives,
            "epoch": epoch,
            "seed": SEED,
            "training_pairs": len(pairs),
            "batch_size": args.batch_size,
            "review_mode": args.review_mode,
            "learning_rate": args.learning_rate,
            "temperature": args.temperature,
            "mean_training_loss": running_loss.item() / steps,
        }
        with TemporaryDirectory(dir=args.checkpoints_dir) as directory:
            staging = Path(directory) / checkpoint.name
            model.save_pretrained(staging, safe_serialization=True)
            tokenizer.save_pretrained(staging)
            (staging / "training_metrics.json").write_text(
                json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
            )
            staging.rename(checkpoint)
        print(f"Saved {checkpoint}; mean loss {metrics['mean_training_loss']:.4f}", flush=True)


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=directory)
    parser.add_argument("--split", type=Path,
                        default=directory / "validation_outputs" / "validation_query_ids.json")
    parser.add_argument("--checkpoints-dir", type=Path)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--hard-negatives", type=int, default=0)
    parser.add_argument("--embedding-cache", type=Path, default=directory / "validation_outputs")
    parser.add_argument("--review-mode", choices=("concat", "separate"), default="concat")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.checkpoints_dir is None:
        args.checkpoints_dir = directory / "ltr_checkpoints"
        if args.review_mode == "separate":
            args.checkpoints_dir /= "separate"
    if args.batch_size < 2 or args.epochs < 1:
        parser.error("Require a batch size of at least two and at least one epoch")
    if not 0 < args.learning_rate < float("inf") or not 0 < args.temperature < float("inf"):
        parser.error("Learning rate and temperature must be positive and finite")
    if not 0 <= args.hard_negatives <= 10:
        parser.error("Use zero to ten hard negatives per query")
    if args.hard_negatives and (args.init_checkpoint is None or args.review_mode != "concat"):
        parser.error("Hard negatives require --init-checkpoint and concatenated reviews")
    train(args)
