# LambdaMART reranker (Stage 2)

Reranks the top-100 weighted-RRF candidates (BERT-IDF dense + BM25, k=15, 1.75:1)
with LightGBM lambdarank. Ranking is always over the full 50,000-item catalog.

Validation (5-fold grouped CV over the fixed 2,000 queries): RRF R@10 0.5175 -> LambdaMART 0.5825.
See cv_metrics.json.

## Validation features (CPU, ~5 min)
python ltr_features.py --data-dir .. --split ../validation_outputs/validation_query_ids.json \
  --dense ../validation_outputs/bert_idf_best/dense_top200.jsonl \
  --bm25 ../validation_outputs/bert_idf_best/bm25_top200.jsonl --out val_feats.npz
python ltr_cv.py val_feats.npz

## Test submission
1. On GPU: `python evaluate_idf_hybrid.py submit --encoder-checkpoint <bert_idf best> --output-dir <OUT>`
   (writes <OUT>/dense_test_top200.jsonl and <OUT>/bm25_test_top200.jsonl)
2. python ltr_features.py --data-dir .. --split ../validation_outputs/validation_query_ids.json \
     --queries ../test_queries.json --dense <OUT>/dense_test_top200.jsonl \
     --bm25 <OUT>/bm25_test_top200.jsonl --out test_feats.npz      (CPU, ~50 min)
3. python ltr_predict.py --data-dir .. --train-features val_feats.npz \
     --test-features test_feats.npz --out ../2022320078_final.csv
