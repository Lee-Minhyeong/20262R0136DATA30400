# Experiment results

## IDF-weighted MiniLM hybrid validation

The 2,000-query validation run used the same frozen
`sentence-transformers/msmarco-MiniLM-L6-cos-v5` encoder for reviews and
products, review mean-IDF weights with temperature 1.0, and equal-weight
RRF with k=60. No additional encoder or reranker training was performed.

| Stage | Recall@10 | Recall@50 | Recall@100 | Recall@200 |
| --- | ---: | ---: | ---: | ---: |
| IDF-weighted MiniLM Dense | 0.25650 | 0.46850 | 0.56550 | 0.65500 |
| BM25 | 0.17650 | 0.37350 | 0.49000 | 0.60050 |
| Dense + BM25 RRF | 0.31350 | 0.51600 | 0.61750 | 0.70550 |
| Public MiniLM cross-encoder on RRF top 100 | 0.27600 | — | — | — |

The public `cross-encoder/ms-marco-MiniLM-L6-v2` reranker reduced top-10
hits from 627 to 552 (net -75) on the fixed split. RRF candidates at ranks
101–200 contained 176 more targets than the top 100. No uniform review
weighting control was run, so the effect of IDF weighting alone is unknown.
Kaggle testing was skipped.

### MiniLM with one epoch of task-specific LTR

The same IDF weighting (temperature 1.0) and product text fields were kept.
MiniLM was fine-tuned on the 18,000 training queries with binary list-wise
LTR and in-batch negatives. The checkpoint was `minilm_idf_checkpoints/epoch_1`.

| Stage | Recall@10 | Recall@50 | Recall@100 | Recall@200 |
| --- | ---: | ---: | ---: | ---: |
| Fine-tuned IDF-weighted MiniLM Dense | 0.39550 | 0.65550 | 0.76750 | 0.86050 |
| Fine-tuned MiniLM + BM25, equal-weight RRF (k=60) | 0.40700 | 0.64650 | 0.75600 | 0.83850 |

Dense gained 278 top-10 hits over the pretrained MiniLM baseline. Equal-weight
RRF gained 23 top-10 hits over fine-tuned Dense while losing 23 top-100 hits
and 44 top-200 hits on net. No reranker result was reported for this run.

### MiniLM continuation with validation-based checkpoint selection

Starting from the one-epoch MiniLM checkpoint (Dense Recall@10 0.39550),
the new optimizer ran up to five additional epochs. Validation Recall@10
was 0.40250, 0.40800, 0.44100, 0.44350, and 0.43800 in order.
The best checkpoint was `minilm_idf_checkpoints/early_stop/additional_epoch_4`
at 0.44350 (887/2,000), a gain of 96 hits over the starting checkpoint and
52 fewer hits than BERT LTR at two epochs (939/2,000). Training reached
the maximum of five additional epochs with one consecutive non-improvement,
so the two-epoch patience condition did not trigger. Weighted RRF on the
best MiniLM checkpoint has not been evaluated.

## Baselines and other experiments

### BERT with IDF-weighted review pooling and additional LTR

Starting from the A two-epoch BERT checkpoint, the shared encoder was
trained with separate review encoding and fixed IDF-weighted pooling.
The 2,000-query validation Dense Recall@10 after each additional epoch
was 0.44800, 0.44600, 0.47350, 0.46850, and 0.48400.
Additional epoch 5 was best (968/2,000), 29 more top-10 hits than A with
concatenated reviews (0.46950). The run reached its five-additional-epoch
cap before the two-epoch no-improvement condition was triggered. RRF and
Kaggle results have not been reported for this checkpoint.

Local RRF selection used the top 200 from this BERT checkpoint and BM25.
Among 323 configurations on the fixed validation split, k=15 with BERT:BM25
weights 1.75:1 achieved the highest Recall@10, 0.51750 (1,035/2,000).
It added 106 hits and lost 39 relative to BERT alone. The highest
Recall@100 was 0.87050 at k=80 and weights 2.5:1, with Recall@10 0.51150.
These are validation-selected settings. No Kaggle result is recorded.

A focused Recall@100 search covered 739 configurations in total. The
selected k=60, BERT:BM25 2.25:1 setting achieved Recall@100 of 0.87150
(1,743/2,000), with 41 newly covered targets and 22 lost versus BERT
alone. Before reranking, its Recall@10 was 0.51250. No cross-encoder
result is recorded for this candidate set.

| Model | Validation Recall@10 | Validation Recall@50 | Kaggle Recall@10 |
| --- | ---: | ---: | ---: |
| BM25 (k1=1.5, b=0.75, five reviews concatenated) | 0.17650 (353/2,000) | 0.37350 (747/2,000) | 0.19780 |
| BERT Dense (bert-base-uncased, masked mean pooling, cosine, five reviews concatenated) | 0.02350 (47/2,000) | 0.06950 (139/2,000) | 0.02427 |
| BERT Dense + binary list-wise LTR (in-batch negatives, 1 epoch) | 0.44700 (894/2,000) | 0.74150 (1,483/2,000) | 0.46046 |
| BERT Dense + binary list-wise LTR (in-batch negatives, 2 epochs) | 0.46950 (939/2,000) | 0.76350 (1,527/2,000) | Pending |
| Frozen A 2-epoch encoder, sentence mean pooling | 0.27450 (549/2,000) | 0.54550 (1,091/2,000) | Skipped |
| Frozen A 2-epoch encoder, SCStory-inspired sentence attention (1 epoch) | 0.41600 (832/2,000) | 0.72300 (1,446/2,000) | Skipped |
| B: BERT LTR epoch 1, separate review encoding at inference | 0.39050 (781/2,000) | 0.69150 (1,383/2,000) | Skipped |
| C: BERT LTR epoch 1, separate review encoding in training and inference | 0.39100 (782/2,000) | 0.70600 (1,412/2,000) | Skipped |
| A + BM25, equal-weight RRF (k=60, top 50 each) | 0.41200 (824/2,000) | 0.68650 (1,373/2,000) | Skipped |
| A + BM25, weighted RRF (k=60, weights 1.1:1) | 0.44800 (896/2,000) | 0.70050 (1,401/2,000) | Skipped |
| A + BM25, weighted RRF (k=60, weights 2:1) | 0.46200 (924/2,000) | 0.74150 (1,483/2,000) | 0.46641 |

Validation uses 2,000 fixed queries from train_gold.json (seed 42), searched
against all 50,000 catalog items. The remaining 18,000 queries are available for
training. Run `python evaluate_bm25.py` to reproduce the split and local metrics.
The Kaggle scores were reported by the student.

The SageMaker BERT validation reused the 50,000 cached catalog embeddings.
Query encoding and search took 27.91 seconds, with 1.08 GiB peak GPU memory
allocated by PyTorch. Of 2,000 queries, 655 exceeded the 512-token input limit.

The BERT Dense Kaggle prediction file is archived locally at
`dense_submission/2022320078_final.csv`. It passed submission validation
for all 19,858 test queries.

The BERT LTR validation used the `ltr_checkpoints/epoch_1` checkpoint trained
on the remaining 18,000 queries. It retained the baseline's concatenated
reviews, 512-token limit, masked mean pooling, and cosine scoring.
The student-reported SageMaker run took 28.91 seconds for query encoding and
search, allocated up to 1.08 GiB of GPU memory, and had 655 queries over the
token limit. Relative to untrained-for-search BERT Dense, recall increased by
0.42350 at 10 and 0.67200 at 50. Relative to BM25, it increased by 0.27050
at 10 and 0.36800 at 50.

The BERT LTR Kaggle prediction file is archived locally at
`ltr_submission/2022320078_final.csv`. It passed submission validation for
all 19,858 test queries.

## Review encoding experiment B

B reused the concatenation-trained `ltr_checkpoints/epoch_1` and its cached
catalog embeddings. At inference, it averaged the five independently encoded
review vectors and normalized the result. Compared with concatenated inference
(A), recall declined by 0.05650 at 10 and 0.05000 at 50. Query encoding and
search took 102.5 seconds versus 28.91 seconds for A. Peak GPU allocation was
1.05 GiB and catalog setup took 1.1 seconds.

With separate encoding, 105 of 2,000 queries had at least one review longer
than 512 tokens, compared with 655 over the limit when concatenated. B's
Recall@10 was 293/655 (0.44733) in the group whose concatenated input exceeded
512 tokens and 488/1,345 (0.36283) in the remaining group. A's group-specific
scores are needed to measure the change for each group.

## Review encoding experiment C

C used `ltr_checkpoints/separate/epoch_1` with separate review encoding in
both training and inference. Compared with B, it gained 1 hit at 10 and
29 hits at 50. Compared with A, it lost 112 hits at 10 and 71 at 50.
Query encoding and search took 99.37 seconds, with 1.05 GiB peak GPU
allocation. The number of queries with at least one review over the
512-token limit remained 105. Recall@10 was 289/655 (0.44122) for the group
whose concatenated input exceeded the limit and 493/1,345 (0.36654) for
the remaining group. A is the selected BERT LTR variant for fusion with BM25.

Equal-weight RRF added 142 top-10 hits and lost 212 relative to A, for a net
loss of 70 hits. The candidate union before truncation contained the correct
item for 1,567/2,000 queries (0.78350), 84 more than A's top 50 alone.

With weights 1.1:1, RRF gained 140 top-10 hits and lost 138 relative to A.
With weights 2:1, it gained 129 and lost 99, for a net gain of 30 hits.
At 2:1 and k=60, the lowest A-only top-50 score (2/110) exceeds the
highest BM25-only score (1/61), so the top-50 candidate set is unchanged
from A. The gain comes from reordering those candidates.
The student's Kaggle result improved from 0.46046 to 0.46641 (+0.00595),
compared with a validation improvement of +0.01500.

## ColBERT-style independent retrieval pilot

On the first 200 fixed validation queries, token ANN followed by MaxSim
achieved Recall@10 of 0.360 (72/200) and Recall@50 of 0.690 (138/200).
The ANN shortlist of at most 100 products contained 159 targets. Adding
ColBERT's top 50 to the A and BM25 top-50 union raised candidate recall from
0.795 (159/200) to 0.820 (164/200), recovering 5 of the 41 prior misses.
The 2:1 RRF baseline reached Recall@10 of 0.425 on the same 200 queries.

The student-reported run used A's epoch 1 checkpoint, nprobe=8, and 32 token
neighbors. The 13,888,425-token index took 1,846.13 seconds to set up.
Search took 296.26 seconds, with 0.68 GiB peak GPU allocation. All queries
returned at least 50 candidates. Full validation and Kaggle testing are pending.

## Product category graph ablation

On the 2,000 fixed validation queries, top-level review category accuracy was
0.90300. Product category accuracy increased from 0.96200 (product features
only) to 0.97050 with one-hop mean GraphSAGE over 10 neighbors.
With category weight 0.1, Recall@10 was 0.46200 for 2:1 RRF, 0.46250
with product-only category scores, and 0.46200 with GraphSAGE category scores
(924, 925, and 924 hits). Both product classifiers reached their 20-iteration
cap with a convergence warning. The CPU run took 24.62 seconds.
GraphSAGE did not improve retrieval at this setting. Kaggle testing was skipped.

## A trained for two epochs

The `ltr_checkpoints/concat_2epoch/epoch_2` checkpoint improved over A's
one-epoch checkpoint by 45 top-10 hits and 44 top-50 hits on the fixed
validation split. Query encoding and search took 28.16 seconds with 1.08 GiB
peak GPU allocation. Recall@10 was 301/655 for queries over the 512-token
limit and 638/1,345 for the remaining queries.

## SCStory-inspired sentence attention

Both sentence variants used the frozen A 2-epoch encoder and the same
catalog embeddings as A. The attention module was trained with list-wise
LTR on 18,000 queries. Attention improved over sentence mean pooling by
283 top-10 hits and 355 top-50 hits, but fell below concatenated A by
107 top-10 hits and 81 top-50 hits. Of the 2,000 validation queries,
35 exceeded the 64-sentence limit.

## IDF-weighted BERT and lexical reranking

The best dense checkpoint was `bert_idf_checkpoints/early_stop/additional_epoch_5`
at Recall@10 0.48400. Two continuation epochs reached 0.47750 and 0.47450,
triggering early stopping. The best validation RRF for Recall@10 used k=15
and BERT:BM25 weights 1.75:1, reaching 0.51750.

On the saved k=60, 2.25:1 RRF candidates, reranking the first 100 with
lexical strength 0.1 raised the 0.51250 baseline to 0.51450 for title overlap,
0.51500 for model identifiers, 0.51250 for specifications and 0.51300 for
the combined features. The selected test configuration is k=15, 1.75:1 RRF.
