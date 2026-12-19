"""Cross-encoder v2: hard-negative listwise training and candidate scoring.

Stages
  mine   dense top-100 for the 18,000 training queries (GPU, uses the BERT-IDF encoder)
  train  listwise softmax over 1 positive + N hard negatives, all five reviews kept
  score  score RRF top-K candidates of a query set; output feeds ltr_features.py --ce-scores

Every product is scored over the full candidate list; no item is filtered out.
Review text never leaves the machine.
"""
import argparse
import json
import math
import random
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

SEED = 42
FIELDS = ("title", "store", "features", "description")


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def load_rankings(path):
    with open(path, encoding="utf-8") as handle:
        return {r["query_id"]: r["item_ids"] for r in map(json.loads, handle)}


def fuse(dense, bm25, k=15, dense_weight=1.75):
    scores = {}
    for ranking, weight in ((dense, dense_weight), (bm25, 1.0)):
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    pos = {item: rank for rank, item in enumerate(dense)}
    return sorted(scores, key=lambda item: (-scores[item], pos.get(item, len(dense)), item))


class PairEncoder:
    """[CLS] product [SEP] r1 [SEP] r2 ... [SEP]; each review gets an equal token budget."""

    def __init__(self, tokenizer, max_len, product_len):
        self.tok, self.max_len, self.product_len = tokenizer, max_len, product_len
        self.cls, self.sep = tokenizer.cls_token_id, tokenizer.sep_token_id
        self.cache = {}

    def product_ids(self, item_id, product):
        if item_id not in self.cache:
            text = " | ".join(product.get(f) or "" for f in FIELDS)
            self.cache[item_id] = self.tok(text, add_special_tokens=False, truncation=True,
                                           max_length=self.product_len)["input_ids"]
        return self.cache[item_id]

    def review_ids(self, reviews, budget):
        ids = self.tok([r["text"] for r in reviews], add_special_tokens=False)["input_ids"]
        # Give short reviews what they need and share the rest among long ones.
        alloc, remaining, pending = [0] * len(ids), budget, sorted(range(len(ids)), key=lambda i: len(ids[i]))
        while pending:
            share = remaining // len(pending)
            i = pending.pop(0)
            alloc[i] = min(len(ids[i]), share)
            remaining -= alloc[i]
        out = []
        for i, seq in enumerate(ids):
            out += seq[:alloc[i]] + [self.sep]
        return out

    def batch(self, pairs, device):
        """pairs: list of (review_ids, product_ids)."""
        rows, types = [], []
        for review, product in pairs:
            first = [self.cls] + product + [self.sep]
            rows.append(first + review)
            types.append([0] * len(first) + [1] * len(review))
        width = max(map(len, rows))
        pad = self.tok.pad_token_id or 0
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        tt = torch.zeros((len(rows), width), dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for j, (r, t) in enumerate(zip(rows, types)):
            ids[j, :len(r)] = torch.tensor(r)
            tt[j, :len(t)] = torch.tensor(t)
            mask[j, :len(r)] = 1
        out = {"input_ids": ids.to(device), "attention_mask": mask.to(device)}
        if "token_type_ids" in self.tok.model_input_names:
            out["token_type_ids"] = tt.to(device)
        return out

    def review_budget(self):
        return self.max_len - self.product_len - 2 - 5


def mine(a, gold, catalog):
    sys.path.insert(0, str(a.data_dir))
    import evaluate_idf_hybrid as hybrid
    from generate_rrf_submission import write_rankings

    val = set(json.load(open(a.split)))
    training = [q for q in gold if q["query_id"] not in val]
    args = Namespace(encoder="bert", encoder_checkpoint=a.encoder_checkpoint, device="cuda",
                     output_dir=a.output_dir, batch_size=32, temperature=1.0, data_dir=a.data_dir)
    vectorizer = hybrid.fit_review_idf(training)
    model, _ = hybrid.load_encoder(args)
    products = hybrid.catalog_embeddings(model, catalog, a.data_dir / "catalog.json", args)
    item_ids = [item["item_id"] for item in catalog]
    rankings = hybrid.rank_queries(args, training, vectorizer, model, products, item_ids, 100)
    write_rankings(a.output_dir / "train_dense_top100.jsonl", training, rankings)


def train(a, gold, catalog):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    products = {item["item_id"]: item for item in catalog}
    val = set(json.load(open(a.split)))
    training = [q for q in gold if q["query_id"] not in val]
    mined = load_rankings(a.output_dir / "train_dense_top100.jsonl")
    tok = AutoTokenizer.from_pretrained(a.base_model)
    enc = PairEncoder(tok, a.max_len, a.product_len)
    model = AutoModelForSequenceClassification.from_pretrained(a.base_model, num_labels=1).to(a.device)
    # A different run name gives a different (still deterministic) data order and negatives.
    rng = random.Random(SEED if a.run_name == "ce_v2" else f"{SEED}-{a.run_name}")
    steps_per_epoch = math.ceil(len(training) / a.queries_per_step)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps_per_epoch * a.epochs),
                                            steps_per_epoch * a.epochs)
    use_bf16 = a.device == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(1, a.epochs + 1):
        model.train()
        order = training[:]
        rng.shuffle(order)
        start = time.perf_counter()
        for step in range(steps_per_epoch):
            batch = order[step * a.queries_per_step:(step + 1) * a.queries_per_step]
            pairs = []
            for q in batch:
                pool = [i for i in mined[q["query_id"]] if i != q["item_id"]]
                # Half the negatives from the hardest 10, the rest from ranks 10-100.
                hard = rng.sample(pool[:10], min(a.negatives // 2, len(pool[:10])))
                rest = rng.sample(pool[10:], a.negatives - len(hard))
                review = enc.review_ids(q["reviews"], enc.review_budget())
                for item in [q["item_id"]] + hard + rest:
                    pairs.append((review, enc.product_ids(item, products[item])))
            inputs = enc.batch(pairs, a.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(**inputs).logits.float().view(len(batch), a.negatives + 1)
            loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long,
                                                                       device=a.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if (step + 1) % 100 == 0 or step + 1 == steps_per_epoch:
                el = time.perf_counter() - start
                print(f"epoch {epoch} step {step + 1}/{steps_per_epoch} loss {loss.item():.4f} "
                      f"{el / (step + 1):.2f}s/step", flush=True)
            if a.max_steps and step + 1 >= a.max_steps:
                break
        out = a.output_dir / f"{a.run_name}_epoch_{epoch}"
        model.save_pretrained(out)
        tok.save_pretrained(out)
        print(f"saved {out}", flush=True)


def score(a, gold, catalog):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    products = {item["item_id"]: item for item in catalog}
    if a.queries:
        queries = json.load(open(a.queries, encoding="utf-8"))
    else:
        val = set(json.load(open(a.split)))
        queries = [q for q in gold if q["query_id"] in val]
    if a.rrf:
        cands = load_rankings(a.rrf)
    else:
        dense, bm25 = load_rankings(a.dense), load_rankings(a.bm25)
        cands = {qid: fuse(dense[qid], bm25[qid]) for qid in dense}
    tok = AutoTokenizer.from_pretrained(a.checkpoint)
    enc = PairEncoder(tok, a.max_len, a.product_len)
    model = AutoModelForSequenceClassification.from_pretrained(a.checkpoint).to(a.device).eval()
    use_bf16 = a.device == "cuda" and torch.cuda.is_bf16_supported()
    hits = 0
    start = time.perf_counter()
    with open(a.out, "w", encoding="utf-8") as handle, torch.inference_mode():
        for n, q in enumerate(queries, 1):
            items = cands[q["query_id"]][:a.depth]
            review = enc.review_ids(q["reviews"], enc.review_budget())
            scores = []
            for s in range(0, len(items), a.score_batch):
                chunk = items[s:s + a.score_batch]
                inputs = enc.batch([(review, enc.product_ids(i, products[i])) for i in chunk], a.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    scores += model(**inputs).logits.float().squeeze(-1).tolist()
            handle.write(json.dumps({"query_id": q["query_id"], "item_ids": items, "scores": scores}) + "\n")
            if "item_id" in q:
                top = [items[i] for i in np.argsort(-np.array(scores), kind="stable")[:10]]
                hits += q["item_id"] in top
            if n % 500 == 0 or n == len(queries):
                print(f"scored {n}/{len(queries)} ({time.perf_counter() - start:.0f}s)"
                      + (f" CE-only R@10 {hits / n:.4f}" if "item_id" in q else ""), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("mine", "train", "score"))
    p.add_argument("--data-dir", type=Path, default=Path("."))
    p.add_argument("--split", type=Path, default=Path("validation_outputs/validation_query_ids.json"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/ce_v2"))
    p.add_argument("--encoder-checkpoint", type=Path, help="BERT-IDF dense checkpoint (mine)")
    p.add_argument("--base-model", default="google/electra-base-discriminator")
    p.add_argument("--checkpoint", type=Path, help="Trained cross-encoder (score)")
    p.add_argument("--queries", type=Path, help="Query file for score (default: validation split)")
    p.add_argument("--rrf", type=Path, help="Saved RRF top-200 for score")
    p.add_argument("--dense", type=Path)
    p.add_argument("--bm25", type=Path)
    p.add_argument("--out", type=Path, help="Score output JSONL")
    p.add_argument("--depth", type=int, default=100)
    p.add_argument("--run-name", default="ce_v2", help="Checkpoint prefix (use a new one when continuing training)")
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--product-len", type=int, default=128)
    p.add_argument("--negatives", type=int, default=15)
    p.add_argument("--queries-per-step", type=int, default=4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-steps", type=int, default=0, help="Debug: stop each epoch early")
    p.add_argument("--score-batch", type=int, default=100)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    seed_all()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    gold = json.load(open(a.data_dir / "train_gold.json", encoding="utf-8"))
    catalog = json.load(open(a.data_dir / "catalog.json", encoding="utf-8"))
    {"mine": mine, "train": train, "score": score}[a.stage](a, gold, catalog)


if __name__ == "__main__":
    main()
