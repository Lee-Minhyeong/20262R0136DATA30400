"""Fine-tune BERT with binary list-wise loss and in-batch negatives."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from dense_baseline import MAX_INPUT_TOKENS, MODEL, embed, product_text, review_text
from evaluate_bm25 import SEED, validation_queries
from kaggle_submission import load_json


def training_pairs(data_dir, split_path):
    if not split_path.is_file():
        raise FileNotFoundError(f"Copy the fixed BM25 validation manifest to {split_path}")
    gold = load_json(data_dir / "train_gold.json")
    held_out = {query["query_id"] for query in validation_queries(gold, split_path)}
    training = [query for query in gold if query["query_id"] not in held_out]
    if len(training) != 18_000 or len({query["item_id"] for query in training}) != len(training):
        raise ValueError("Expected 18,000 training pairs with distinct positive item IDs")
    products = {item["item_id"]: item for item in load_json(data_dir / "catalog.json")}
    return [(review_text(query), product_text(products[query["item_id"]])) for query in training]


def listwise_loss(queries, products, temperature):
    import torch

    logits = (queries.float() @ products.float().T) / temperature
    labels = torch.arange(len(queries), device=queries.device)
    return torch.nn.functional.cross_entropy(logits, labels)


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
    pairs = training_pairs(args.data_dir, args.split)
    args.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, use_safetensors=True).to(device).train()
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
        for query_texts, product_texts in loader:
            if len(query_texts) < 2:
                continue
            inputs = tokenizer(
                list(query_texts) + list(product_texts), padding=True, truncation=True,
                max_length=MAX_INPUT_TOKENS, return_tensors="pt",
            ).to(device)
            optimizer.zero_grad(set_to_none=True)
            with (torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()):
                vectors = embed(inputs, model)
            queries, products = vectors.split(len(query_texts))
            loss = listwise_loss(queries, products, args.temperature)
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
            "epoch": epoch,
            "seed": SEED,
            "training_pairs": len(pairs),
            "batch_size": args.batch_size,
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
    parser.add_argument("--checkpoints-dir", type=Path, default=directory / "ltr_checkpoints")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.batch_size < 2 or args.epochs < 1:
        parser.error("Require a batch size of at least two and at least one epoch")
    if not 0 < args.learning_rate < float("inf") or not 0 < args.temperature < float("inf"):
        parser.error("Learning rate and temperature must be positive and finite")
    train(args)
