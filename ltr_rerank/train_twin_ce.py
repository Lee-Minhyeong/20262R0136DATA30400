"""Review-to-review cross-encoder: are two review sets about the same product?

train  anchor half of a training query vs. its own other half (positive) and the other
       halves of 7 TF-IDF hard-negative training queries (listwise softmax)
score  val:  anchor half of each validation query vs. other halves of its 50 candidates
             (proxy check; prints R@1/R@10)
       test: all five test reviews vs. all five reviews of each of its 50 candidate
             training queries; writes {query_id, item_ids, scores} for twin fusion
Inputs come from prep_twin.py. Review text never leaves the machine.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cross_encoder_v2 import seed_all  # noqa: E402

SEED = 42


class TwinEncoder:
    def __init__(self, tok, max_len):
        self.tok, self.max_len = tok, max_len
        self.cls, self.sep = tok.cls_token_id, tok.sep_token_id
        self.cache = {}

    def side(self, key, texts, budget):
        """Token ids for a review set; each review gets a fair share of the budget."""
        if key not in self.cache:
            self.cache[key] = self.tok(texts, add_special_tokens=False)["input_ids"]
        ids = self.cache[key]
        alloc, remaining = [0] * len(ids), budget
        pending = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        while pending:
            share = remaining // len(pending)
            i = pending.pop(0)
            alloc[i] = min(len(ids[i]), share)
            remaining -= alloc[i]
        out = []
        for i, seq in enumerate(ids):
            out += seq[:alloc[i]]
        return out

    def batch(self, pairs, device):
        half = (self.max_len - 3) // 2
        rows, types = [], []
        for (ka, ta), (kb, tb) in pairs:
            left = [self.cls] + self.side(ka, ta, half) + [self.sep]
            right = self.side(kb, tb, half) + [self.sep]
            rows.append(left + right)
            types.append([0] * len(left) + [1] * len(right))
        width = max(map(len, rows))
        ids = torch.full((len(rows), width), self.tok.pad_token_id or 0, dtype=torch.long)
        tt = torch.zeros_like(ids)
        mask = torch.zeros_like(ids)
        for j, (r, t) in enumerate(zip(rows, types)):
            ids[j, :len(r)] = torch.tensor(r)
            tt[j, :len(t)] = torch.tensor(t)
            mask[j, :len(r)] = 1
        out = {"input_ids": ids.to(device), "attention_mask": mask.to(device)}
        if "token_type_ids" in self.tok.model_input_names:
            out["token_type_ids"] = tt.to(device)
        return out


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "score-val", "score-test"))
    p.add_argument("--data-dir", type=Path, default=Path("."))
    p.add_argument("--prep-dir", type=Path, default=Path("outputs/twin_prep"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/twin_ce"))
    p.add_argument("--base-model", default="google/electra-base-discriminator")
    p.add_argument("--checkpoint", type=Path, help="Trained twin model (score stages)")
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--negatives", type=int, default=7)
    p.add_argument("--queries-per-step", type=int, default=4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="Debug: score only the first N queries")
    p.add_argument("--score-batch", type=int, default=50)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    seed_all()
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    gold = {q["query_id"]: q for q in json.load(open(a.data_dir / "train_gold.json", encoding="utf-8"))}
    halves = json.load(open(a.prep_dir / "twin_halves.json"))  # query_id -> twin-half review indices
    texts = lambda qid, idx: [gold[qid]["reviews"][i]["text"] for i in idx]
    a.output_dir.mkdir(parents=True, exist_ok=True)
    use_bf16 = a.device == "cuda" and torch.cuda.is_bf16_supported()

    if a.stage == "train":
        rows = load(a.prep_dir / "twin_train.jsonl")
        tok = AutoTokenizer.from_pretrained(a.base_model)
        enc = TwinEncoder(tok, a.max_len)
        model = AutoModelForSequenceClassification.from_pretrained(a.base_model, num_labels=1).to(a.device)
        rng = random.Random(SEED)
        steps = math.ceil(len(rows) / a.queries_per_step)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps * a.epochs), steps * a.epochs)
        for epoch in range(1, a.epochs + 1):
            model.train()
            rng.shuffle(rows)
            start = time.perf_counter()
            for step in range(steps):
                batch = rows[step * a.queries_per_step:(step + 1) * a.queries_per_step]
                pairs = []
                for r in batch:
                    qid = r["query_id"]
                    anchor = (("A", qid), texts(qid, r["anchor"]))
                    negs = rng.sample(r["negatives"][:10], a.negatives // 2)
                    negs += rng.sample([n for n in r["negatives"] if n not in negs], a.negatives - len(negs))
                    for other in [qid] + negs:
                        pairs.append((anchor, (("B", other), texts(other, halves[other]))))
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(**enc.batch(pairs, a.device)).logits.float().view(len(batch), a.negatives + 1)
                loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long, device=a.device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                if (step + 1) % 100 == 0 or step + 1 == steps:
                    print(f"epoch {epoch} step {step + 1}/{steps} loss {loss.item():.4f} "
                          f"{(time.perf_counter() - start) / (step + 1):.2f}s/step", flush=True)
                if a.max_steps and step + 1 >= a.max_steps:
                    break
            out = a.output_dir / f"twin_ce_epoch_{epoch}"
            model.save_pretrained(out)
            tok.save_pretrained(out)
            print(f"saved {out}", flush=True)
        return

    tok = AutoTokenizer.from_pretrained(a.checkpoint)
    enc = TwinEncoder(tok, a.max_len)
    model = AutoModelForSequenceClassification.from_pretrained(a.checkpoint).to(a.device).eval()
    if a.stage == "score-val":
        rows = load(a.prep_dir / "twin_val.jsonl")
        queries = {r["query_id"]: (("A", r["query_id"]), texts(r["query_id"], r["anchor"])) for r in rows}
        side = lambda other: (("B", other), texts(other, halves[other]))
        out_path = a.output_dir / "twin_val_scores.jsonl"
    else:
        rows = load(a.prep_dir / "twin_test.jsonl")
        test = {q["query_id"]: q for q in json.load(open(a.data_dir / "test_queries.json", encoding="utf-8"))}
        queries = {r["query_id"]: (("T", r["query_id"]), [x["text"] for x in test[r["query_id"]]["reviews"]])
                   for r in rows}
        side = lambda other: (("F", other), texts(other, range(5)))
        out_path = a.output_dir / "twin_test_scores.jsonl"
    if a.limit:
        rows = rows[:a.limit]
    hits1 = hits10 = 0
    start = time.perf_counter()
    with open(out_path, "w", encoding="utf-8") as handle, torch.inference_mode():
        for n, r in enumerate(rows, 1):
            cands = r["candidates"]
            scores = []
            for s in range(0, len(cands), a.score_batch):
                chunk = cands[s:s + a.score_batch]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    scores += model(**enc.batch([(queries[r["query_id"]], side(c)) for c in chunk],
                                                a.device)).logits.float().squeeze(-1).tolist()
            order = np.argsort(-np.array(scores), kind="stable")
            ranked = [cands[i] for i in order]
            handle.write(json.dumps({"query_id": r["query_id"], "train_query_ids": ranked,
                                     "item_ids": [gold[c]["item_id"] for c in ranked],
                                     "scores": [scores[i] for i in order]}) + "\n")
            if a.stage == "score-val":
                hits1 += ranked[0] == r["query_id"]
                hits10 += r["query_id"] in ranked[:10]
            if n % 500 == 0 or n == len(rows):
                msg = f"scored {n}/{len(rows)} ({time.perf_counter() - start:.0f}s)"
                if a.stage == "score-val":
                    msg += f" twin R@1 {hits1 / n:.4f} R@10 {hits10 / n:.4f}"
                print(msg, flush=True)


if __name__ == "__main__":
    main()
