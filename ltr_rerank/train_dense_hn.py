"""Continue training the BERT-IDF dense retriever with mined hard negatives (GPU).

Each step: B training queries, each with its positive product and H hard negatives sampled
from the current model's top-30 (outputs/ce_v2/train_dense_top100.jsonl, made by
train_cross_encoder_v2.py mine). Every query is scored against all B*(1+H) products in the
step (positives of other queries + all hard negatives), listwise softmax, temperature 0.05.
After each epoch: validation dense Recall@10/100/200 on the fixed 2,000 queries, checkpoint saved.
"""
import argparse
import json
import random
import sys
import time
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path

import torch

SEED = 42


def main(a):
    sys.path.insert(0, str(a.data_dir))
    import evaluate_idf_hybrid as H
    from dense_baseline import review_texts
    from train_bert_ltr import listwise_loss

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    gold = json.load(open(a.data_dir / "train_gold.json", encoding="utf-8"))
    catalog = json.load(open(a.data_dir / "catalog.json", encoding="utf-8"))
    val_ids = set(json.load(open(a.data_dir / "validation_outputs/validation_query_ids.json")))
    training = [q for q in gold if q["query_id"] not in val_ids]
    validation = [q for q in gold if q["query_id"] in val_ids]
    mined = {r["query_id"]: r["item_ids"] for r in map(json.loads, open(a.mined, encoding="utf-8"))}
    products = {item["item_id"]: H.retrieval_text(item) for item in catalog}
    item_ids = list(products)

    args = Namespace(encoder="bert", encoder_checkpoint=a.encoder_checkpoint, device=a.device,
                     batch_size=64, temperature=1.0, output_dir=a.output_dir)
    model, _ = H.load_encoder(args)
    idf = H.fit_review_idf(training)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr)
    mixed = a.device == "cuda" and torch.cuda.is_bf16_supported()
    rng = random.Random(SEED)
    a.output_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(epoch):
        model.eval()
        with torch.inference_mode():
            vectors = model.encode(list(products.values()), batch_size=128, normalize_embeddings=True,
                                   convert_to_tensor=True, show_progress_bar=False).float()
            ranks = list(H.rank_queries(args, validation, idf, model, vectors, item_ids, 200))
        out = {f"recall_at_{k}": sum(q["item_id"] in r[:k] for q, r in zip(validation, ranks)) / len(validation)
               for k in (10, 50, 100, 200)}
        print(f"epoch {epoch} validation dense {json.dumps(out)}", flush=True)
        return out

    history = [{"epoch": 0, **evaluate(0)}] if a.eval_start else []
    for epoch in range(1, a.epochs + 1):
        model.train()
        order = training[:]
        rng.shuffle(order)
        steps = len(order) // a.batch
        start = time.perf_counter()
        for step in range(steps):
            batch = order[step * a.batch:(step + 1) * a.batch]
            positives = {q["item_id"] for q in batch}
            negatives = []
            for q in batch:
                pool = [i for i in mined[q["query_id"]][:a.pool] if i not in positives]
                negatives += rng.sample(pool, a.hard)
            reviews = [t for q in batch for t in review_texts(q)]
            texts = reviews + [products[q["item_id"]] for q in batch] + [products[i] for i in negatives]
            inputs = H.training_features(model, texts)
            idf_scores = torch.tensor([H.mean_idf(t, idf) for t in reviews], device=model.device)
            optimizer.zero_grad(set_to_none=True)
            with (torch.autocast("cuda", dtype=torch.bfloat16) if mixed else nullcontext()):
                emb = model(inputs)["sentence_embedding"]
            emb = torch.nn.functional.normalize(emb.float(), dim=1)
            rv, pv = emb[:len(reviews)], emb[len(reviews):]
            qv = H.weighted_query_vectors(rv.reshape(len(batch), 5, -1), idf_scores.reshape(len(batch), 5), 1.0)
            loss = listwise_loss(qv, pv, temperature=0.05)  # products: positives first, then all negatives
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if (step + 1) % 100 == 0 or step + 1 == steps:
                print(f"epoch {epoch} step {step + 1}/{steps} loss {loss.item():.4f} "
                      f"{(time.perf_counter() - start) / (step + 1):.2f}s/step", flush=True)
            if a.max_steps and step + 1 >= a.max_steps:
                break
        path = a.output_dir / f"hn_epoch_{epoch}"
        model.save(str(path), safe_serialization=True)
        print(f"saved {path}", flush=True)
        history.append({"epoch": epoch, **evaluate(epoch)})
        (a.output_dir / "history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("."))
    p.add_argument("--encoder-checkpoint", type=Path, required=True)
    p.add_argument("--mined", type=Path, default=Path("outputs/ce_v2/train_dense_top100.jsonl"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/dense_hn"))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--hard", type=int, default=4)
    p.add_argument("--pool", type=int, default=30)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval-start", action="store_true", help="Also evaluate the starting checkpoint")
    main(p.parse_args())
