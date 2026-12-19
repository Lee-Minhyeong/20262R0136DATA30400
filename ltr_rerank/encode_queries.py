"""Encode review sets with the BERT-IDF query encoder (GPU) for review-to-review matching.

Writes <out>/query_vectors.npz with float16, L2-normalised vectors:
  train_ids/train   all 20,000 train_gold queries (five reviews each)
  test_ids/test     all 19,858 test queries
  proxy_a/proxy_b   train_gold queries split into reviews 1-2 and 3-5 (proxy check)
Uses the same IDF-weighted review pooling as evaluate_idf_hybrid.py.
"""
import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch


def main(a):
    sys.path.insert(0, str(a.data_dir))
    import evaluate_idf_hybrid as hybrid

    torch.manual_seed(42)
    gold = json.load(open(a.data_dir / "train_gold.json", encoding="utf-8"))
    test = json.load(open(a.data_dir / "test_queries.json", encoding="utf-8"))
    val = set(json.load(open(a.data_dir / "validation_outputs/validation_query_ids.json")))
    training = [q for q in gold if q["query_id"] not in val]
    args = Namespace(encoder="bert", encoder_checkpoint=a.encoder_checkpoint, device=a.device,
                     output_dir=a.out, batch_size=a.batch_size, temperature=1.0)
    vectorizer = hybrid.fit_review_idf(training)
    model, _ = hybrid.load_encoder(args)

    def encode(review_sets):
        out = []
        for s in range(0, len(review_sets), a.batch_size):
            batch = review_sets[s:s + a.batch_size]
            texts = [t for reviews in batch for t in reviews]
            with torch.inference_mode():
                v = model.encode(texts, batch_size=128, normalize_embeddings=True,
                                 convert_to_tensor=True, show_progress_bar=False).float()
            idf = torch.tensor([hybrid.mean_idf(t, vectorizer) for t in texts], device=v.device)
            start = 0
            for reviews in batch:
                n = len(reviews)
                w = (idf[start:start + n] / 1.0).softmax(0)
                out.append(torch.nn.functional.normalize((v[start:start + n] * w[:, None]).sum(0), dim=0)
                           .cpu().numpy().astype(np.float16))
                start += n
            if (s // a.batch_size) % 100 == 0:
                print(f"encoded {s + len(batch)}/{len(review_sets)}", flush=True)
        return np.stack(out)

    if a.limit:
        gold, test = gold[:a.limit], test[:a.limit]
    texts = lambda q: [r["text"] for r in q["reviews"]]
    a.out.mkdir(parents=True, exist_ok=True)
    result = {
        "train_ids": np.array([q["query_id"] for q in gold]),
        "train": encode([texts(q) for q in gold]),
        "test_ids": np.array([q["query_id"] for q in test]),
        "test": encode([texts(q) for q in test]),
        "proxy_a": encode([texts(q)[:2] for q in gold]),
        "proxy_b": encode([texts(q)[2:] for q in gold]),
    }
    np.savez(a.out / "query_vectors.npz", **result)
    print(f"saved {a.out / 'query_vectors.npz'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("."))
    p.add_argument("--encoder-checkpoint", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0, help="Debug: encode only the first N queries")
    p.add_argument("--out", type=Path, default=Path("outputs/query_vectors"))
    main(p.parse_args())
