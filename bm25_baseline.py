"""Local BM25 retrieval. Review text is never logged or sent over a network."""

import argparse
from array import array
from collections import Counter
import heapq
import math
from pathlib import Path
import re

from kaggle_submission import TOP_K, load_json, write_submission

TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text):
    return TOKEN.findall(text.lower())


class BM25:
    """Okapi BM25 with positive IDF and linear query term frequency.

    Ties follow catalog order, including queries with no matching tokens.
    Compact inverted postings avoid scanning every document for every token.
    """

    def __init__(self, catalog, k1=1.5, b=0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Require k1 > 0 and 0 <= b <= 1")
        self.item_ids = [item["item_id"] for item in catalog]
        if len(self.item_ids) < TOP_K or len(set(self.item_ids)) != len(self.item_ids):
            raise ValueError("Catalog needs at least 10 distinct item IDs")
        counts = []
        lengths = []
        document_frequency = Counter()
        for item in catalog:
            text = "\n".join(item.get(field) or "" for field in
                             ("title", "store", "features", "description"))
            count = Counter(tokenize(text))
            counts.append(count)
            lengths.append(sum(count.values()))
            document_frequency.update(count.keys())
        average_length = sum(lengths) / len(lengths) or 1.0
        self.postings = {}
        size = len(catalog)
        for index, count in enumerate(counts):
            normalization = k1 * (1 - b + b * lengths[index] / average_length)
            for token, frequency in count.items():
                df = document_frequency[token]
                idf = math.log1p((size - df + 0.5) / (df + 0.5))
                weight = idf * frequency * (k1 + 1) / (frequency + normalization)
                if token not in self.postings:
                    self.postings[token] = (array("I"), array("d"))
                indices, weights = self.postings[token]
                indices.append(index)
                weights.append(weight)

    def predict(self, query):
        """Shared submission interface: full query -> ranked item IDs."""
        return self.search(query["reviews"])

    def search(self, reviews, top_k=TOP_K):
        if not 1 <= top_k <= len(self.item_ids):
            raise ValueError("Invalid top_k")
        if len(reviews) != 5:
            raise ValueError("Each query must contain exactly five reviews")
        text = "\n".join(review["text"] for review in reviews)
        scores = {}
        for token, frequency in Counter(tokenize(text)).items():
            posting = self.postings.get(token)
            if posting is not None:
                for index, weight in zip(*posting):
                    scores[index] = scores.get(index, 0.0) + frequency * weight
        ranked = heapq.nsmallest(top_k, scores, key=lambda i: (-scores[i], i))
        if len(ranked) < top_k:
            selected = set(ranked)
            for index in range(len(self.item_ids)):
                if index not in selected:
                    ranked.append(index)
                    if len(ranked) == top_k:
                        break
        return [self.item_ids[index] for index in ranked]


def generate_submission(data_dir=".", output="2022320078_final.csv", k1=1.5, b=0.75):
    """Convenience wrapper using the shared submission writer."""
    data_dir = Path(data_dir)
    catalog = load_json(data_dir / "catalog.json")
    queries = load_json(data_dir / "test_queries.json")
    if len(catalog) != 50_000 or len(queries) != 19_858:
        raise ValueError("Unexpected catalog or test query count")
    print("Building BM25 index...", flush=True)
    model = BM25(catalog, k1=k1, b=b)
    return write_submission(queries, model.item_ids, model.predict, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, default=Path("2022320078_final.csv"))
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    args = parser.parse_args()
    generate_submission(args.data_dir, args.output, args.k1, args.b)
