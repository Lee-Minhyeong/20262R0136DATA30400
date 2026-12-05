# Experiment results

| Model | Validation Recall@10 | Validation Recall@50 | Kaggle Recall@10 |
| --- | ---: | ---: | ---: |
| BM25 (k1=1.5, b=0.75, five reviews concatenated) | 0.17650 (353/2,000) | 0.37350 (747/2,000) | 0.19780 |
| BERT Dense (bert-base-uncased, masked mean pooling, cosine, five reviews concatenated) | 0.02350 (47/2,000) | 0.06950 (139/2,000) | 0.02427 |
| BERT Dense + binary list-wise LTR (in-batch negatives, 1 epoch) | 0.44700 (894/2,000) | 0.74150 (1,483/2,000) | 0.46046 |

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
