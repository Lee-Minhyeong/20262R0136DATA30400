# Results summary (for the report)

Validation: 2,000 fixed held-out queries from train_gold.json (seed 42), full 50,000-item catalog.
Kaggle: public leaderboard Recall@10.

## Main table

| # | Method | Val R@10 | Kaggle R@10 |
|---|---|---:|---:|
| 1 | BM25 (k1=1.5, b=0.75, 5 reviews concatenated) | 0.1765 | 0.19780 |
| 2 | BERT dense, no fine-tuning | 0.0235 | 0.02427 |
| 3 | BERT dense + list-wise LTR fine-tuning (1 epoch) | 0.4470 | 0.46046 |
| 4 | (3) + BM25 weighted RRF (2:1) | 0.4620 | 0.46641 |
| 5 | BERT dense, IDF-weighted review pooling (best ckpt) | 0.4840 | - |
| 6 | (5) + BM25 weighted RRF (k=15, 1.75:1) | 0.5175 | 0.52059 |
| 7 | (6) top-100 + LambdaMART reranker (23 features) | 0.5825 | 0.60076 |
| 8 | (7) + review-to-review matching vs training queries (TF-IDF, w=0.5) | -* | 0.64276 |
| 9 | (8) with word+char TF-IDF and high-confidence boost | -* | 0.64558 |
| 10 | Cross-encoder (ELECTRA-base, 15 hard negatives, 1 epoch) alone on (6) top-100 | 0.6330 | - |
| 11 | (7) + cross-encoder features | 0.6570 | 0.67710 |
| 12 | **(11) + review-to-review matching (w=0.4, boost)  - final** | -* | **0.70389** |

\* Validation answers are never training gold items, so review-to-review matching can only
cost points there (e.g. (11) 0.657 -> 0.609 at w=0.4); its benefit is only measurable on Kaggle.

## Ablations and negative results

| Experiment | Result |
|---|---|
| LambdaMART without lexical features (title IDF cover, store match, title BM25, ...) | Val 0.5825 -> 0.525 |
| LambdaMART without category-classifier features | Val 0.5825 -> 0.586 (no effect) |
| Public MS MARCO MiniLM cross-encoder on RRF top-100 | Val 0.3135 -> 0.276 (hurts) |
| Demote training gold items (penalty 1 / remove) | Kaggle 0.60076 -> 0.48020 / 0.33125 |
| Review matching weight (CE pipeline): 0.25 / 0.4 / 0.5 / 0.6 | Kaggle 0.69966 / 0.70389 / 0.70349 / 0.70007 |
| Review matching with fine-tuned BERT review embeddings added | Kaggle 0.637-0.639 (worse than TF-IDF only) |
| Review matching TF-IDF variants (proxy: 2 reviews -> other 3, among 20k) | word 1-2gram 0.361, word 1gram 0.408, +char 0.411 |
| ColBERT-style MaxSim pilot (200 queries) | 0.360 vs RRF 0.425 |
| Sentence attention pooling | 0.416 vs concatenated 0.4695 |
| GraphSAGE product-category graph | no change (0.462) |

## Key findings for the discussion
- Candidate recall (top-100) is 0.85; 15% of errors are unreachable by any reranker.
- Wrong top-1 predictions are rarely same-store or near-duplicate titles (14 and 4 of 536 misses),
  so errors come from weak matching, not product variants.
- About 45% of correct test predictions are training gold items (professor confirmed training items
  can be test answers). Their five training reviews give a second, product-independent signal.
- Fine-tuned BERT review embeddings did not help review matching: the encoder was trained to map
  training reviews toward their product, so it duplicates the product-matching signal.
