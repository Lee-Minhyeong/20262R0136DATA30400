"""Validate IDF-weighted dense retrieval, saving 200 RRF candidates and reranking 100."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time

from bm25_baseline import BM25
from cross_encoder_rerank import pair_batch
from dense_baseline import MAX_INPUT_TOKENS, file_digest, review_text, review_texts
from evaluate_bm25 import SEED, validation_queries
from evaluate_rrf import fuse, load_rankings
from generate_rrf_submission import bm25_rankings, write_rankings
from kaggle_submission import TOP_K, load_json, write_submission
from train_bert_ltr import listwise_loss


MINILM_MODEL = "sentence-transformers/msmarco-MiniLM-L6-cos-v5"
MINILM_RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
RETRIEVAL_DEPTH = 200
RERANK_DEPTH = 100


def mean_idf(text, vectorizer):
    vocabulary = vectorizer.vocabulary_
    indices = [vocabulary[token] for token in vectorizer.build_analyzer()(text)
               if token in vocabulary]
    return float(vectorizer.idf_[indices].mean()) if indices else 1.0


def weighted_query_vectors(review_vectors, mean_scores, temperature):
    import torch

    weights = (mean_scores / temperature).softmax(dim=1)
    combined = (review_vectors * weights.unsqueeze(-1)).sum(dim=1)
    return torch.nn.functional.normalize(combined, dim=1)


def retrieval_text(product):
    return "\n".join(product.get(field) or "" for field in ("title", "features", "description"))


def fit_review_idf(training):
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer()
    vectorizer.fit(review for query in training for review in review_texts(query))
    print(f"Fitted IDF on {len(training) * 5:,} training reviews", flush=True)
    return vectorizer


def training_features(model, texts):
    import torch

    preprocess = getattr(model, "preprocess", None)
    features = preprocess(texts) if callable(preprocess) else model.tokenize(texts)
    return {name: value.to(model.device) if torch.is_tensor(value) else value
            for name, value in features.items()}


def load_encoder(args):
    from sentence_transformers import SentenceTransformer

    checkpoint = args.encoder_checkpoint
    source = str(checkpoint.resolve()) if checkpoint is not None else MINILM_MODEL
    model = SentenceTransformer(source, device=args.device, local_files_only=checkpoint is not None)
    if args.encoder == "bert" and checkpoint is not None and not (checkpoint / "modules.json").is_file():
        model.max_seq_length = MAX_INPUT_TOKENS
    return model, source


def train_epoch(args, model, optimizer, training, products, idf, rng, epoch):
    import torch

    model.train()
    mixed = model.device.type == "cuda" and torch.cuda.is_bf16_supported()
    order = list(training)
    rng.shuffle(order)
    steps = (len(order) + args.train_batch_size - 1) // args.train_batch_size
    for step, start in enumerate(range(0, len(order), args.train_batch_size), start=1):
        batch = order[start:start + args.train_batch_size]
        if len(batch) < 2:
            continue
        reviews = [review for query in batch for review in review_texts(query)]
        texts = reviews + [products[query["item_id"]] for query in batch]
        inputs = training_features(model, texts)
        idf_scores = torch.tensor([mean_idf(text, idf) for text in reviews], device=model.device)
        optimizer.zero_grad(set_to_none=True)
        with (torch.autocast("cuda", dtype=torch.bfloat16) if mixed else nullcontext()):
            embeddings = model(inputs)["sentence_embedding"]
        embeddings = torch.nn.functional.normalize(embeddings.float(), dim=1)
        review_vectors, positive_vectors = embeddings.split([len(reviews), len(batch)])
        query_vectors = weighted_query_vectors(review_vectors.reshape(len(batch), 5, -1),
                                               idf_scores.reshape(len(batch), 5), args.temperature)
        loss = listwise_loss(query_vectors, positive_vectors, temperature=0.05)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0 or step == steps:
            print(f"Epoch {epoch}: {step:,}/{steps:,} steps; batch loss {loss.item():.4f}", flush=True)


def save_encoder(model, checkpoint, metadata):
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=checkpoint.parent) as temporary:
        staging = Path(temporary) / "checkpoint"
        model.save(str(staging), safe_serialization=True)
        (staging / "training_metrics.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(checkpoint.resolve())
    print(f"Saved encoder checkpoint: {checkpoint}", flush=True)


def dense_validation_recall(args, model, validation, products, idf):
    catalog_vectors = model.encode(list(products.values()), batch_size=args.batch_size,
                                   normalize_embeddings=True, convert_to_tensor=True,
                                   show_progress_bar=True).float()
    rankings = rank_queries(args, validation, idf, model, catalog_vectors, list(products), 10)
    hits = sum(query["item_id"] in ranked for query, ranked in zip(validation, rankings))
    return hits / len(validation)


def train_encoder(args, training, validation, catalog):
    import torch

    early = args.stage == "train-early"
    destination = args.early_run_dir if early else args.training_checkpoint
    if destination.exists():
        raise FileExistsError(f"Training output already exists: {destination}")
    if len({query["item_id"] for query in training}) != len(training):
        raise ValueError("In-batch negatives require distinct positive products")
    model, source = load_encoder(args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    idf = fit_review_idf(training)
    products = {item["item_id"]: retrieval_text(item) for item in catalog}
    rng = random.Random(SEED)
    metadata = {
        "initial_model": source, "training_queries": len(training),
        "batch_size": args.train_batch_size, "seed": SEED, "learning_rate": args.learning_rate,
        "idf_temperature": args.temperature, "ltr_temperature": 0.05,
    }
    if not early:
        train_epoch(args, model, optimizer, training, products, idf, rng, 1)
        save_encoder(model, destination, {**metadata, "epochs": 1})
        return

    baseline = args.initial_recall
    if baseline is None:
        baseline = dense_validation_recall(args, model, validation, products, idf)
    print(f"Starting checkpoint Recall@10: {baseline:.5f}", flush=True)
    best, missed = baseline, 0
    best_path = args.encoder_checkpoint
    history = []
    destination.mkdir(parents=True)
    for epoch in range(1, args.max_epochs + 1):
        train_epoch(args, model, optimizer, training, products, idf, rng, epoch)
        score = dense_validation_recall(args, model, validation, products, idf)
        improved = score > best
        if improved:
            best, missed = score, 0
            best_path = destination / f"additional_epoch_{epoch}"
            save_encoder(model, best_path, {**metadata, "additional_epochs": epoch, "recall_at_10": score})
        else:
            missed += 1
        history.append({"additional_epoch": epoch, "recall_at_10": score, "improved": improved})
        print(f"Additional epoch {epoch}: Recall@10 {score:.5f}; best {best:.5f}; "
              f"epochs without improvement {missed}/{args.patience}", flush=True)
        summary = {
            "initial_recall_at_10": baseline, "best_recall_at_10": best,
            "best_checkpoint": str(best_path), "history": history,
            "early_stopped": missed >= args.patience,
        }
        (destination / "early_stopping_metrics.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        if missed >= args.patience:
            break
    print(json.dumps(summary, indent=2), flush=True)


def catalog_embeddings(model, catalog, catalog_path, args):
    import numpy as np
    import torch

    fingerprint = file_digest(catalog_path)
    revision = getattr(model[0].auto_model.config, "_commit_hash", None) or "default"
    if args.encoder_checkpoint is not None:
        revision = file_digest(args.encoder_checkpoint / "model.safetensors")
    family = "bert" if args.encoder == "bert" else "minilm_cos_v5"
    cache = args.output_dir / f"{family}_title_features_description_{revision}_{fingerprint}.npy"
    if cache.is_file():
        matrix = np.load(cache, allow_pickle=False)
        print(f"Loaded product vectors from {cache}", flush=True)
    else:
        matrix = model.encode([retrieval_text(item) for item in catalog],
                              batch_size=args.batch_size, normalize_embeddings=True,
                              show_progress_bar=True)
        with NamedTemporaryFile(dir=cache.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            with temporary.open("wb") as handle:
                np.save(handle, matrix, allow_pickle=False)
            temporary.replace(cache)
        finally:
            temporary.unlink(missing_ok=True)
    if matrix.shape != (len(catalog), model.get_sentence_embedding_dimension()):
        raise ValueError("Unexpected catalog embedding shape")
    return torch.from_numpy(matrix).to(model.device, dtype=torch.float32)


def rank_queries(args, queries, vectorizer, model, products, item_ids, depth):
    import torch
    for start in range(0, len(queries), args.batch_size):
        batch = [review_texts(query) for query in queries[start:start + args.batch_size]]
        texts = [review for reviews in batch for review in reviews]
        vectors = model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True,
                               convert_to_tensor=True, show_progress_bar=False).float()
        idf = torch.tensor([mean_idf(text, vectorizer) for text in texts], device=model.device)
        weighted = weighted_query_vectors(vectors.reshape(len(batch), 5, -1),
                                          idf.reshape(len(batch), 5), args.temperature)
        indices = (weighted @ products.T).topk(depth, dim=1).indices.cpu().tolist()
        for row in indices:
            yield [item_ids[i] for i in row]


def dense_rankings(args, queries, training, catalog):
    started = time.perf_counter()
    vectorizer = fit_review_idf(training)
    model, _ = load_encoder(args)
    products = catalog_embeddings(model, catalog, args.data_dir / "catalog.json", args)
    item_ids = [item["item_id"] for item in catalog]
    yield from rank_queries(args, queries, vectorizer, model, products, item_ids, RETRIEVAL_DEPTH)
    print(f"Dense retrieval finished in {time.perf_counter() - started:.1f} seconds", flush=True)


def reranked_top10(review, candidates, score_batch, batch_size):
    subset = candidates[:RERANK_DEPTH]
    scores = []
    for start in range(0, len(subset), batch_size):
        scores.extend(score_batch(review, subset[start:start + batch_size]))
    return [item for item, _ in sorted(zip(subset, scores), key=lambda pair: -pair[1])[:10]]


def rerank(args, queries, rankings, products):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = Path(args.reranker)
    local = path.is_dir()
    source = str(path.resolve()) if local else args.reranker
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, local_files_only=local, use_safetensors=True
    ).to(device).eval()

    def score(review, item_ids):
        inputs = pair_batch(tokenizer, [review] * len(item_ids),
                            [products[item] for item in item_ids], device)
        return model(**inputs).logits.squeeze(-1).tolist()

    start = time.perf_counter()
    with torch.inference_mode():
        for index, query in enumerate(queries, start=1):
            yield reranked_top10(review_text(query), rankings[query["query_id"]], score, args.batch_size)
            if index == 5 or index % 25 == 0 or index == len(queries):
                elapsed = time.perf_counter() - start
                print(f"Reranked {index:,}/{len(queries):,} queries in {elapsed:.1f} seconds",
                      flush=True)


def recalls(queries, rankings, cutoffs):
    return {f"recall_at_{k}": sum(q["item_id"] in rankings[q["query_id"]][:k] for q in queries)
            / len(queries) for k in cutoffs}


def submit(args, training, catalog):
    queries = load_json(args.data_dir / "test_queries.json")
    query_ids = {query["query_id"] for query in queries}
    if len(queries) != 19_858 or len(query_ids) != len(queries):
        raise ValueError("Expected 19,858 unique test queries")
    item_ids = [item["item_id"] for item in catalog]
    dense_path = args.output_dir / "dense_test_top200.jsonl"
    bm25_path = args.output_dir / "bm25_test_top200.jsonl"
    write_rankings(dense_path, queries, dense_rankings(args, queries, training, catalog))
    if not bm25_path.is_file():
        write_rankings(bm25_path, queries, bm25_rankings(BM25(catalog), queries, top_k=RETRIEVAL_DEPTH))
    dense = load_rankings(dense_path, query_ids, set(item_ids), top_k=RETRIEVAL_DEPTH)
    sparse = load_rankings(bm25_path, query_ids, set(item_ids), top_k=RETRIEVAL_DEPTH)

    def predict(query):
        query_id = query["query_id"]
        return fuse(dense[query_id], sparse[query_id], args.rrf_k, args.dense_weight)[:TOP_K]

    write_submission(queries, item_ids, predict, args.output_dir / "2022320078_final.csv")


def main(args):
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.split.is_file():
        raise FileNotFoundError(f"Missing fixed validation split: {args.split}")
    gold = load_json(args.data_dir / "train_gold.json")
    queries = validation_queries(gold, args.split)
    held_out = {query["query_id"] for query in queries}
    training = [query for query in gold if query["query_id"] not in held_out]
    catalog = load_json(args.data_dir / "catalog.json")
    catalog_ids = {item["item_id"] for item in catalog}
    if len(catalog) != 50_000 or len(catalog_ids) != len(catalog):
        raise ValueError("Expected 50,000 unique products")
    if args.stage == "submit":
        submit(args, training, catalog)
        return
    if args.stage in ("train", "train-early"):
        train_encoder(args, training, queries, catalog)
        return
    top200_path = args.rrf_candidates or args.output_dir / "rrf_top200.jsonl"
    metrics_path = args.output_dir / "metrics.json"
    if args.stage != "rerank":
        dense_path = args.output_dir / "dense_top200.jsonl"
        bm25_path = args.output_dir / "bm25_top200.jsonl"
        write_rankings(dense_path, queries, dense_rankings(args, queries, training, catalog))
        if not bm25_path.is_file():
            write_rankings(bm25_path, queries, bm25_rankings(BM25(catalog), queries, top_k=RETRIEVAL_DEPTH))
        dense = load_rankings(dense_path, held_out, catalog_ids, top_k=RETRIEVAL_DEPTH)
        sparse = load_rankings(bm25_path, held_out, catalog_ids, top_k=RETRIEVAL_DEPTH)
        merged = (fuse(dense[q["query_id"]], sparse[q["query_id"]], 60)[:RETRIEVAL_DEPTH] for q in queries)
        write_rankings(top200_path, queries, merged)
        metrics = {
            "dense_encoder": str(args.encoder_checkpoint) if args.encoder_checkpoint is not None else MINILM_MODEL,
            "queries": len(queries), "temperature": args.temperature, "rrf_k": 60,
            "dense": recalls(queries, dense, (10, 50, 100, 200)),
            "bm25": recalls(queries, sparse, (10, 50, 100, 200)),
        }
    elif args.rrf_candidates is None:
        metrics = load_json(metrics_path)
    else:
        metrics = {"queries": len(queries), "rrf_candidates": str(top200_path)}
    combined = load_rankings(top200_path, held_out, catalog_ids, top_k=RETRIEVAL_DEPTH)
    metrics["rrf"] = recalls(queries, combined, (10, 50, 100, 200))
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if args.stage != "retrieve":
        path = args.output_dir / "reranked_top10.jsonl"
        products = {item["item_id"]: retrieval_text(item) for item in catalog}
        write_rankings(path, queries, rerank(args, queries, combined, products))
        final = load_rankings(path, held_out, catalog_ids, top_k=10)
        metrics["reranker"] = args.reranker
        metrics["reranked_first_100"] = recalls(queries, final, (10,))
        added = lost = 0
        for query in queries:
            query_id, target = query["query_id"], query["item_id"]
            before, after = target in combined[query_id][:10], target in final[query_id]
            added += after and not before
            lost += before and not after
        metrics["top10_changes_vs_rrf"] = {"added": added, "lost": lost}
    serialized = json.dumps(metrics, indent=2)
    metrics_path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "train-early", "all", "retrieve", "rerank", "submit"))
    parser.add_argument("--rrf-k", type=int, default=15, help="RRF constant for test submission")
    parser.add_argument("--dense-weight", type=float, default=1.75, help="Dense RRF weight for test submission")
    parser.add_argument("--data-dir", type=Path, default=directory)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--encoder", choices=("bert", "minilm"), default="bert")
    parser.add_argument("--encoder-checkpoint", type=Path, help="Local retrieval encoder checkpoint")
    parser.add_argument("--training-checkpoint", type=Path)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-epochs", type=int, default=5, help="Maximum additional epochs for train-early")
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--initial-recall", type=float, help="Already measured Dense Recall@10 for the starting checkpoint")
    parser.add_argument("--early-run-dir", type=Path)
    parser.add_argument("--split", type=Path,
                        default=directory / "validation_outputs" / "validation_query_ids.json")
    parser.add_argument("--reranker", help="Public model ID or local cross-encoder checkpoint")
    parser.add_argument("--rrf-candidates", type=Path,
                        help="Use an existing top-200 JSONL file in rerank mode")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()
    if args.rrf_k < 1 or not 0 < args.dense_weight < math.inf:
        parser.error("Use a positive RRF constant and finite positive dense weight")
    if args.rrf_candidates is not None:
        if args.stage != "rerank":
            parser.error("--rrf-candidates requires rerank mode")
        if not args.rrf_candidates.is_file():
            parser.error(f"Missing saved RRF candidates: {args.rrf_candidates}")
        if args.output_dir is None:
            args.output_dir = args.rrf_candidates.parent / (args.rrf_candidates.stem + "_rerank")
    custom_encoder = args.encoder_checkpoint is not None
    if args.encoder == "bert" and args.encoder_checkpoint is None:
        args.encoder_checkpoint = directory / "ltr_checkpoints" / "concat_2epoch" / "epoch_2"
    if args.reranker is None:
        if args.encoder == "bert":
            checkpoint = directory / "cross_encoder_checkpoints" / "epoch_1"
            if args.stage in ("all", "rerank") and not (checkpoint / "model.safetensors").is_file():
                parser.error(f"Missing BERT cross-encoder checkpoint: {checkpoint}")
            args.reranker = str(checkpoint)
        else:
            args.reranker = MINILM_RERANKER
    checkpoints = directory / f"{args.encoder}_idf_checkpoints"
    args.training_checkpoint = args.training_checkpoint or checkpoints / "epoch_1"
    args.early_run_dir = args.early_run_dir or checkpoints / "early_stop"
    if not math.isfinite(args.temperature) or args.temperature <= 0 or args.batch_size < 1 or args.train_batch_size < 2:
        parser.error("Use a positive finite temperature and train batch size of at least two")
    if (args.stage != "rerank" and args.encoder_checkpoint is not None
            and not (args.encoder_checkpoint / "model.safetensors").is_file()):
        parser.error(f"Missing retrieval encoder checkpoint: {args.encoder_checkpoint}")
    if args.stage == "train-early" and args.encoder_checkpoint is None:
        parser.error("train-early requires --encoder-checkpoint")
    if not 0 < args.learning_rate < math.inf or min(args.max_epochs, args.patience) < 1:
        parser.error("Use a positive finite learning rate, epoch cap and patience")
    if args.initial_recall is not None and not 0 <= args.initial_recall <= 1:
        parser.error("--initial-recall must be in [0, 1]")
    if args.output_dir is None:
        folder = f"{args.encoder}_idf" + ("_ltr" if custom_encoder else "")
        root = "rrf_submission" if args.stage == "submit" else "validation_outputs"
        args.output_dir = directory / root / folder
    main(args)
