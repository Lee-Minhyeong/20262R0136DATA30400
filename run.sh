#!/usr/bin/env bash
# Reproduces the final Kaggle submission (public Recall@10 0.79715): 2022320078_final.csv
#
#   bash run.sh          CPU only. Uses the saved retrieval rankings and cross-encoder scores in
#                        artifacts/ (download link in README.md). About 2-3 hours on 4 CPU cores.
#   bash run.sh --full   Also regenerates those rankings and scores from the trained checkpoints
#                        (needs a CUDA GPU; about 15 hours on one NVIDIA L4, or about 8 hours on an A100).
set -euo pipefail
cd "$(dirname "$0")"
pip install -q -r requirements.txt

A=artifacts
VAL=validation_outputs/bert_idf_best

if [[ "${1:-}" == "--full" ]]; then
  DENSE_OLD=checkpoints/bert_idf_epoch_5     # BERT-IDF bi-encoder
  DENSE_HN=checkpoints/hn_epoch_2            # BERT-IDF + hard-negative training, 2 epochs
  CE_V2=checkpoints/ce_v2_epoch_1            # ELECTRA-base cross-encoder, 1 epoch
  CE_CONT=checkpoints/ce_v2_cont_epoch_1     # + 1 epoch
  CE_V3=checkpoints/ce_v3_epoch_1            # + 1 epoch on hn2-mined negatives
  CE_V4=checkpoints/ce_v4_epoch_1            # + 1 epoch on hn2-mined negatives
  CE_LARGE1=checkpoints/large_v2_epoch_1     # ELECTRA-large cross-encoder, epoch 1 on hn2-mined negatives
  CE_LARGE2=checkpoints/large_v3_epoch_1     # ELECTRA-large cross-encoder, epoch 2 (continued from epoch 1)
  CE_LARGE3=checkpoints/large_v5_epoch_1     # ELECTRA-large cross-encoder, epoch 4
  mkdir -p "$A" outputs/retrieval

  # 1. First-stage retrieval: dense + BM25 top-200 (old encoder and hard-negative encoder)
  python evaluate_idf_hybrid.py retrieve --encoder bert --encoder-checkpoint "$DENSE_OLD" --output-dir "$VAL"
  python evaluate_idf_hybrid.py submit   --encoder bert --encoder-checkpoint "$DENSE_OLD" --output-dir outputs/retrieval/old
  python evaluate_idf_hybrid.py retrieve --encoder bert --encoder-checkpoint "$DENSE_HN"  --output-dir outputs/retrieval/val_hn2
  python evaluate_idf_hybrid.py submit   --encoder bert --encoder-checkpoint "$DENSE_HN"  --output-dir outputs/retrieval/test_hn2
  cp outputs/retrieval/old/dense_test_top200.jsonl      "$A/test_dense_top200.jsonl"
  cp outputs/retrieval/old/bm25_test_top200.jsonl       "$A/test_bm25_top200.jsonl"
  cp outputs/retrieval/val_hn2/dense_top200.jsonl       "$A/val_hn2_dense_top200.jsonl"
  cp outputs/retrieval/test_hn2/dense_test_top200.jsonl "$A/test_hn2_dense_top200.jsonl"

  # 2. Cross-encoder scores
  S="python ltr_rerank/train_cross_encoder_v2.py score --data-dir ."
  $S --checkpoint "$CE_V2" --dense "$VAL/dense_top200.jsonl" --bm25 "$VAL/bm25_top200.jsonl" --depth 100 --out "$A/val_ce_scores.jsonl"
  $S --checkpoint "$CE_V2" --queries test_queries.json --dense "$A/test_dense_top200.jsonl" --bm25 "$A/test_bm25_top200.jsonl" --depth 100 --out "$A/test_ce_scores.jsonl"
  for pair in "hn2:$CE_CONT" "v3:$CE_V3" "v4:$CE_V4" "large1:$CE_LARGE1" "large2:$CE_LARGE2" "large3:$CE_LARGE3"; do
    tag=${pair%%:*}; ckpt=${pair#*:}
    $S --checkpoint "$ckpt" --dense "$A/val_hn2_dense_top200.jsonl" --bm25 "$VAL/bm25_top200.jsonl" --depth 200 --out "$A/val_ce200_$tag.jsonl"
    $S --checkpoint "$ckpt" --queries test_queries.json --dense "$A/test_hn2_dense_top200.jsonl" --bm25 "$A/test_bm25_top200.jsonl" --depth 200 --out "$A/test_ce200_$tag.jsonl"
  done
fi

# 3. LambdaMART features, 7 rankers, hubness-corrected review-to-review matching, final fusion (CPU)
python ltr_rerank/final_submission.py --data-dir . --inputs "$A" --work outputs/final_work --out 2022320078_final.csv
